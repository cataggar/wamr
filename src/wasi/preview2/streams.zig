//! WASI Preview 2 I/O streams and poll.
//!
//! Implements wasi:io/streams (input-stream, output-stream) and
//! wasi:io/poll (pollable) as resource types with read/write operations.

const std = @import("std");
const builtin = @import("builtin");
const tls = @import("tls");
const net_io = @import("../net_io.zig");
const fd_io = @import("../fd_io.zig");
const stdio_kind = @import("../stdio_kind.zig");
const windows_poll = @import("../../platform/windows_poll.zig");

fn cancelFlagSet(raw: *const anyopaque) bool {
    const flag: *const std.atomic.Value(bool) = @ptrCast(@alignCast(raw));
    return flag.load(.acquire);
}

// ── wasi:io/streams — input-stream ──────────────────────────────────────────

/// An input stream resource — a readable byte source.
pub const InputStream = struct {
    source: Source,
    /// A TCP or TLS stream that gets no byte for this long fails with
    /// `error.ConnectionTimedOut`; zero waits for ever. A receive timeout on the
    /// socket would do the same, but `std.Io` takes its `EAGAIN` for a bug and
    /// panics in Debug builds. Not on Windows.
    read_timeout_ms: u32 = 0,
    /// The socket under a `.tls` source, for `read_timeout_ms`.
    tls_fd: ?std.posix.fd_t = null,
    /// Optional cooperative cancellation flag polled in <= 10 ms slices before
    /// blocking `.fd` / `.tcp_stream` reads (e.g. under `--timeout`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    /// Standard input, whatever is behind it.
    is_stdin: bool = false,
    /// The end was reported. Only requests of length 0 depend on it.
    ended: bool = false,
    /// The source failed, which closes the stream for good.
    broken: bool = false,
    /// Why the last operation failed with `io_error`.
    cause: anyerror = error.InputOutput,

    pub const Source = union(enum) {
        /// Backed by a fixed buffer (e.g., stdin capture).
        buffer: struct {
            data: []const u8,
            pos: usize = 0,
        },
        /// Backed by a host file descriptor.
        fd: std.posix.fd_t,
        /// Backed by a host file. Reads use positional `pread` so multiple
        /// streams over the same file are independent. The `file` pointer
        /// is borrowed from a `wasi:filesystem` descriptor table slot —
        /// the stream does not close it on drop.
        host_file: HostFile,
        /// Backed by a TCP connection. The fd is borrowed from a
        /// `Socket.tcp_stream` — the stream does not close it on drop.
        /// Only `Socket.closeAll` closes the underlying connection.
        tcp_stream: std.posix.fd_t,
        /// Backed by a TLS server connection (HTTPS termination, #609).
        /// The `*tls.Connection` is borrowed — the underlying socket and
        /// the connection are owned by the caller (`serveOneHttpConnectionP3`);
        /// the stream neither closes the fd nor sends `close_notify` on drop.
        tls: *tls.Connection,
        /// Closed / exhausted.
        closed,
    };

    pub const HostFile = struct {
        file: std.Io.File,
        offset: u64 = 0,
    };

    /// False if `fd` has nothing to read within `read_timeout_ms`.
    fn readableInTime(self: *const InputStream, fd: std.posix.fd_t) bool {
        if (comptime builtin.os.tag == .windows) return true;
        if (self.read_timeout_ms == 0) return true;
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        return (std.posix.poll(&pfd, @intCast(self.read_timeout_ms)) catch return true) != 0;
    }

    fn waitFdReadableOrCancelled(fd: std.posix.fd_t, cancel_flag: ?*const std.atomic.Value(bool)) bool {
        if (comptime builtin.os.tag == .windows) {
            return if (cancel_flag) |flag| !flag.load(.acquire) else true;
        }
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        while (true) {
            if (cancel_flag) |flag| if (flag.load(.acquire)) return false;
            const n = std.posix.poll(&pfd, if (cancel_flag == null) -1 else 10) catch return true;
            if (n > 0) return true;
        }
    }

    /// Return when a read would not block, because there are bytes or because
    /// the end is reached. Without an effect on Windows and for TLS.
    pub fn waitReadable(self: *InputStream, cancel_flag: ?*const std.atomic.Value(bool)) void {
        switch (self.source) {
            .fd, .tcp_stream => |fd| _ = waitFdReadableOrCancelled(fd, cancel_flag orelse self.cancel_flag),
            .buffer, .host_file, .tls, .closed => {},
        }
    }

    /// Read up to `len` bytes. Returns the bytes read (may be fewer than len).
    pub fn read(self: *InputStream, buf: []u8) StreamResult {
        return self.readCancellable(buf, self.cancel_flag);
    }

    /// Read up to `len` bytes, checking `cancel_flag` in <= 10 ms slices so
    /// blocking `.fd` / `.tcp_stream` reads abort promptly on timeout.
    ///
    /// A request of length 0 does not touch the source, whose answer would look
    /// like the end. As in Wasmtime, it fails only after the end or a failure was
    /// reported, and never on standard input.
    pub fn readCancellable(self: *InputStream, buf: []u8, cancel_flag: ?*const std.atomic.Value(bool)) StreamResult {
        if (buf.len == 0) return if (self.ended or self.source == .closed) .closed else .{ .ok = 0 };
        if (self.broken) return .closed;
        const result = self.readSource(buf, cancel_flag);
        if (result == .closed) self.reportEnd();
        return result;
    }

    fn reportEnd(self: *InputStream) void {
        self.ended = !self.is_stdin;
    }

    fn failed(self: *@This(), cause: anyerror) StreamResult {
        self.cause = cause;
        self.broken = true;
        self.reportEnd();
        return .{ .err = .io_error };
    }

    pub fn errorOrigin(self: *const InputStream) ErrorOrigin {
        return switch (self.source) {
            .host_file => .filesystem,
            .tcp_stream, .tls => .network,
            else => causeOrigin(self.cause),
        };
    }

    fn readSource(self: *InputStream, buf: []u8, cancel_flag: ?*const std.atomic.Value(bool)) StreamResult {
        const active_cancel = cancel_flag orelse self.cancel_flag;
        switch (self.source) {
            .buffer => |*b| {
                const avail = b.data.len - b.pos;
                if (avail == 0) return .{ .closed = {} };
                const n = @min(avail, buf.len);
                @memcpy(buf[0..n], b.data[b.pos..][0..n]);
                b.pos += n;
                return .{ .ok = n };
            },
            .fd => |fd| {
                if (comptime builtin.os.tag == .windows) {
                    if (active_cancel) |flag| {
                        if (windows_poll.readNeedsWorker(fd)) {
                            const n = windows_poll.readCancellableWithControl(
                                std.heap.page_allocator,
                                null,
                                fd,
                                buf,
                                .{
                                    .context = @ptrCast(flag),
                                    .should_terminate = cancelFlagSet,
                                },
                            ) catch |err| return switch (err) {
                                error.Cancelled => .{ .err = .cancelled },
                                error.WouldBlock => .{ .err = .would_block },
                                error.BadHandle,
                                error.IoError,
                                error.ThreadSpawnFailed,
                                error.WaitFailed,
                                => self.failed(error.InputOutput),
                            };
                            if (n == 0) return .{ .closed = {} };
                            return .{ .ok = n };
                        }
                    }
                }
                if (active_cancel) |flag| {
                    if (!waitFdReadableOrCancelled(fd, flag)) return .{ .err = .cancelled };
                }
                const io = std.Io.Threaded.global_single_threaded.io();
                const file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = false } };
                const bufs = [_][]u8{buf};
                const n = file.readStreaming(io, &bufs) catch |err| return switch (err) {
                    error.EndOfStream => .{ .closed = {} },
                    error.WouldBlock => .{ .err = .would_block },
                    error.NotOpenForReading => .{ .closed = {} },
                    else => self.failed(err),
                };
                if (n == 0) return .{ .closed = {} };
                return .{ .ok = n };
            },
            .host_file => |*hf| {
                const io = std.Io.Threaded.global_single_threaded.io();
                const n = hf.file.readPositionalAll(io, buf, hf.offset) catch |err|
                    return self.failed(err);
                if (n == 0) return .{ .closed = {} };
                hf.offset += n;
                return .{ .ok = n };
            },
            .tcp_stream => |fd| {
                if (active_cancel) |flag| {
                    if (!waitFdReadableOrCancelled(fd, flag)) return .{ .err = .cancelled };
                }
                if (!self.readableInTime(fd)) return self.failed(error.ConnectionTimedOut);
                const io = std.Io.Threaded.global_single_threaded.io();
                var iovecs = [_][]u8{buf};
                const n = net_io.read(io, fd, &iovecs) catch |err|
                    return self.failed(err);
                if (n == 0) return .{ .closed = {} };
                return .{ .ok = n };
            },
            .tls => |conn| {
                // `tls.Connection.read` returns 0 on a clean TLS close
                // (`close_notify`) or peer EOF; TLS / record errors surface
                // as `.io_error` (the library has already emitted an alert
                // on the wire for protocol-level failures).
                // Only bytes that are not decrypted or buffered yet need the socket.
                if (self.tls_fd) |fd| if (conn.cleartext_buf.len == 0 and conn.input.bufferedLen() == 0 and !self.readableInTime(fd))
                    return self.failed(error.ConnectionTimedOut);
                const n = conn.read(buf) catch |err| return self.failed(err);
                if (n == 0) return .{ .closed = {} };
                return .{ .ok = n };
            },
            .closed => return .{ .closed = {} },
        }
    }

    /// Create an input stream from a byte buffer.
    pub fn fromBuffer(data: []const u8) InputStream {
        return .{ .source = .{ .buffer = .{ .data = data } } };
    }

    /// Create an input stream that reads from a host file descriptor
    /// using `std.posix.read` (non-positional). Use for streaming
    /// sources like stdin or a pipe read-end — for seekable files,
    /// prefer `fromHostFile` so multiple streams over the same file
    /// stay independent. The fd is borrowed; the stream does not close
    /// it on drop. Added for #474 live host stdio.
    pub fn fromFd(fd: std.posix.fd_t) InputStream {
        return .{ .source = .{ .fd = fd } };
    }

    /// Create an input stream that reads from a host file at the given offset.
    /// The `file` value is borrowed; the stream does not close it.
    pub fn fromHostFile(file: std.Io.File, offset: u64) InputStream {
        return .{ .source = .{ .host_file = .{ .file = file, .offset = offset } } };
    }

    /// Create an input stream backed by a TCP connection fd.
    /// The fd is borrowed; the stream does not close it.
    pub fn fromTcpStream(fd: std.posix.fd_t) InputStream {
        return .{ .source = .{ .tcp_stream = fd } };
    }

    /// Create an input stream backed by a TLS server connection (#609).
    /// The `*tls.Connection` is borrowed; the stream neither closes the
    /// underlying fd nor sends `close_notify` on drop.
    pub fn fromTlsConn(conn: *tls.Connection) InputStream {
        return .{ .source = .{ .tls = conn } };
    }
};

// ── wasi:io/streams — output-stream ─────────────────────────────────────────

/// An output stream resource — a writable byte sink.
/// True for the errors a socket write produces when the peer has gone
/// away, as opposed to a genuine I/O fault (#616 A8).
///
/// Taken through `anyerror` deliberately: the TLS connection's write
/// path has an inferred error set that varies with the underlying
/// stream type, so naming the variants directly there would not
/// compile. Every name below is a real socket-teardown condition:
/// `netWrite` maps ECONNRESET to `ConnectionResetByPeer` and both
/// EPIPE and ENOTCONN to `SocketUnconnected`, while `BrokenPipe` and
/// `EndOfStream` can surface from file-like and TLS record paths.
pub fn isPeerDisconnectError(err: anyerror) bool {
    return switch (err) {
        error.ConnectionResetByPeer,
        error.SocketUnconnected,
        error.BrokenPipe,
        error.NotOpenForWriting,
        error.EndOfStream,
        => true,
        else => false,
    };
}

pub const ErrorOrigin = enum { io, filesystem, network };

fn causeOrigin(cause: anyerror) ErrorOrigin {
    return switch (cause) {
        error.ConnectionRefused,
        error.ConnectionResetByPeer,
        error.NetworkUnreachable,
        error.NetworkDown,
        error.HostUnreachable,
        error.SocketUnconnected,
        error.Timeout,
        => .network,
        error.AccessDenied,
        error.PermissionDenied,
        error.FileNotFound,
        error.NotDir,
        error.PathAlreadyExists,
        error.IsDir,
        error.NameTooLong,
        error.SymLinkLoop,
        error.FileTooBig,
        error.NoSpaceLeft,
        error.DeviceBusy,
        error.FileBusy,
        error.WouldBlock,
        error.BrokenPipe,
        error.ReadOnlyFileSystem,
        error.InvalidUtf8,
        error.CrossDevice,
        error.DirNotEmpty,
        error.OperationUnsupported,
        error.LinkQuotaExceeded,
        error.DiskQuota,
        error.NotLink,
        => .filesystem,
        else => .io,
    };
}

pub const OutputStream = struct {
    sink: Sink,
    /// An operation failed or the other side is gone, which closes a stream
    /// for good.
    ended: bool = false,
    /// Why the last operation failed with `io_error`.
    cause: anyerror = error.InputOutput,

    pub const Sink = union(enum) {
        /// Backed by a growable buffer (e.g., stdout capture).
        buffer: std.ArrayListUnmanaged(u8),
        /// Backed by a host file descriptor.
        fd: FdSink,
        /// Backed by a host file. Writes use positional `pwrite`. When
        /// `append` is true, every write seeks to end-of-file first
        /// (sampled via `getEndPos`) so concurrent appenders interleave at
        /// record granularity. The `file` pointer is borrowed from a
        /// `wasi:filesystem` descriptor table slot — the stream does not
        /// close it on drop.
        host_file: HostFile,
        /// Backed by a TCP connection. The fd is borrowed from a
        /// `Socket.tcp_stream` — the stream does not close it on drop.
        tcp_stream: std.posix.fd_t,
        /// Backed by a TLS server connection (HTTPS termination, #609).
        /// The `*tls.Connection` is borrowed — owned by the caller
        /// (`serveOneHttpConnectionP3`); the stream does not close it.
        tls: *tls.Connection,
        /// Host-owned synchronous sink. The callback owns all
        /// synchronization and lifetime state; `OutputStream.deinit` does
        /// not destroy the context.
        callback: CallbackSink,
        /// Closed.
        closed,
    };

    pub const FdSink = struct {
        fd: std.posix.fd_t,
        suppress_sigpipe: bool,
        /// A pipe, socket or terminal, where a blocking write can wait.
        may_block: bool = true,
    };

    pub const CallbackSink = struct {
        context: ?*anyopaque,
        write: *const fn (?*anyopaque, []const u8) StreamResult,
        retain_context: ?*const fn (?*anyopaque) bool = null,
        release_context: ?*const fn (?*anyopaque) void = null,
    };

    pub const HostFile = struct {
        file: std.Io.File,
        offset: u64 = 0,
        append: bool = false,
        /// When true, `flush` calls `file.sync(io)` after the most
        /// recent write so any buffered host-side data is persisted.
        /// Threaded from `wasi:filesystem` `descriptor-flags` bits
        /// `file-integrity-sync` / `data-integrity-sync` (#181).
        sync_on_flush: bool = false,
    };

    /// Write bytes to the stream. Returns number of bytes written.
    pub fn write(self: *OutputStream, data: []const u8, allocator: std.mem.Allocator) StreamResult {
        return self.writeCancellable(data, allocator, null);
    }

    /// Write bytes to the stream, aborting a wait for a nonblocking fd when
    /// `cancel_flag` is set.
    pub fn writeCancellable(
        self: *OutputStream,
        data: []const u8,
        allocator: std.mem.Allocator,
        cancel_flag: ?*const std.atomic.Value(bool),
    ) StreamResult {
        if (self.ended) return .closed;
        return self.noteFailure(self.writeSink(data, allocator, cancel_flag));
    }

    pub fn isClosed(self: *const OutputStream) bool {
        return self.ended or self.sink == .closed;
    }

    /// Returns `result` and closes the stream if it is a failure for good.
    pub fn noteFailure(self: *OutputStream, result: StreamResult) StreamResult {
        switch (result) {
            .ok => {},
            .closed => self.ended = true,
            .err => |err| if (err != .would_block) {
                self.ended = true;
            },
        }
        return result;
    }

    fn failed(self: *@This(), cause: anyerror) StreamResult {
        self.cause = cause;
        return .{ .err = .io_error };
    }

    pub fn errorOrigin(self: *const OutputStream) ErrorOrigin {
        return switch (self.sink) {
            .host_file => .filesystem,
            .tcp_stream, .tls => .network,
            else => causeOrigin(self.cause),
        };
    }

    /// Wait until `fd` takes a write, in 10 ms slices while `cancel_flag` can
    /// stop the wait. Null once it does, else the result of the write.
    fn waitWritable(self: *OutputStream, fd: std.posix.fd_t, cancel_flag: ?*const std.atomic.Value(bool)) ?StreamResult {
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
        while (true) {
            if (cancel_flag) |flag| {
                if (flag.load(.acquire)) return .{ .err = .cancelled };
            }
            const ready = std.posix.poll(&pfd, if (cancel_flag == null) -1 else 10) catch
                return self.failed(error.InputOutput);
            if (ready > 0) return null;
        }
    }

    fn writeSink(
        self: *OutputStream,
        data: []const u8,
        allocator: std.mem.Allocator,
        cancel_flag: ?*const std.atomic.Value(bool),
    ) StreamResult {
        switch (self.sink) {
            .buffer => |*b| {
                b.appendSlice(allocator, data) catch return .{ .err = .would_block };
                return .{ .ok = data.len };
            },
            .fd => |sink| {
                const io = std.Io.Threaded.global_single_threaded.io();
                // Only a write that does not wait in write(2) can be
                // cancelled: with a flag, take what fits now, or wait for
                // room and then offer no more than a pipe takes at once.
                const cancellable = cancel_flag != null and sink.may_block;
                var no_wait = true;
                var written: usize = 0;
                while (written < data.len) {
                    if (cancel_flag) |flag| {
                        if (flag.load(.acquire)) return .{ .err = .cancelled };
                    }
                    const rest = data[written..];
                    const result: fd_io.IoError!usize = attempt: {
                        if (comptime builtin.os.tag != .windows) {
                            if (cancellable) {
                                if (no_wait) {
                                    if (fd_io.writeHostNoWait(sink.fd, rest, sink.suppress_sigpipe)) |r| break :attempt r;
                                    no_wait = false;
                                }
                                if (self.waitWritable(sink.fd, cancel_flag)) |stop| return stop;
                                break :attempt fd_io.writeHost(io, sink.fd, rest[0..@min(rest.len, fd_io.max_nonblocking_write)], sink.suppress_sigpipe);
                            }
                        }
                        break :attempt fd_io.writeHost(io, sink.fd, rest, sink.suppress_sigpipe);
                    };
                    const n = result catch |err| switch (err) {
                        error.WouldBlock => {
                            if (comptime builtin.os.tag == .windows)
                                return .{ .err = .would_block };
                            if (self.waitWritable(sink.fd, cancel_flag)) |stop| return stop;
                            continue;
                        },
                        error.BrokenPipe => return .{ .closed = {} },
                        error.IoError => return self.failed(error.InputOutput),
                        else => return self.failed(err),
                    };
                    if (n == 0) return self.failed(error.InputOutput);
                    written += n;
                }
                return .{ .ok = written };
            },
            .host_file => |*hf| {
                const io = std.Io.Threaded.global_single_threaded.io();
                if (hf.append) {
                    hf.offset = hf.file.length(io) catch |err|
                        return self.failed(err);
                }
                hf.file.writePositionalAll(io, data, hf.offset) catch |err|
                    return self.failed(err);
                hf.offset += data.len;
                return .{ .ok = data.len };
            },
            .tcp_stream => |fd| {
                // A zero-length write is a no-op on a socket, and on
                // Windows `netWrite` with an empty buffer fails with
                // `INVALID_PARAMETER` — short-circuit it (e.g. an empty
                // HTTP response body, the `404, ""` case).
                if (data.len == 0) return .{ .ok = 0 };
                const io = std.Io.Threaded.global_single_threaded.io();
                // `netWrite` is a single `sendmsg`, which may accept
                // fewer bytes than offered (a signal landing mid-send on
                // a blocking socket). Reporting `ok(data.len)` for a
                // short send silently drops response body bytes and
                // desynchronises HTTP framing, so loop until the whole
                // slice has been handed to the kernel.
                var no_wait = true;
                var sent: usize = 0;
                while (sent < data.len) {
                    var offered = data[sent..];
                    // As for a pipe: a send that waits for the peer cannot
                    // be cancelled, so with a flag it takes what fits now or
                    // waits for room in slices.
                    if (comptime builtin.os.tag != .windows) {
                        if (cancel_flag) |flag| {
                            if (flag.load(.acquire)) return .{ .err = .cancelled };
                            if (no_wait) {
                                if (fd_io.writeHostNoWait(fd, offered, fd_io.sigpipeHasDefaultAction())) |result| {
                                    const n = result catch |err| switch (err) {
                                        error.WouldBlock => {
                                            if (self.waitWritable(fd, cancel_flag)) |stop| return stop;
                                            continue;
                                        },
                                        error.BrokenPipe => return .{ .closed = {} },
                                        else => return self.failed(err),
                                    };
                                    if (n == 0) return self.failed(error.InputOutput);
                                    sent += n;
                                    continue;
                                }
                                no_wait = false;
                            }
                            if (self.waitWritable(fd, cancel_flag)) |stop| return stop;
                            offered = offered[0..@min(offered.len, fd_io.max_nonblocking_write)];
                        }
                    }
                    const slices = [_][]const u8{offered};
                    const n = net_io.write(io, fd, &.{}, &slices, 1) catch |err| return switch (err) {
                        // The peer has closed the connection. `netWrite` maps
                        // both EPIPE and ENOTCONN to `SocketUnconnected`. A
                        // reset is a failure, because it can lose data that the
                        // peer had not read yet.
                        error.SocketUnconnected => .{ .closed = {} },
                        else => self.failed(err),
                    };
                    if (n == 0) return self.failed(error.InputOutput);
                    sent += n;
                }
                return .{ .ok = data.len };
            },
            .tls => |conn| {
                // `writeAll` encrypts `data` into one or more TLS records
                // and flushes them to the underlying socket. A peer that
                // disappears mid-response surfaces here as the same
                // socket-level errors as the plain path, so it must reach
                // callers as `.closed` too (#616 A8); anything else is a
                // genuine fault (record overflow, encryption failure).
                conn.writeAll(data) catch |err| return if (isPeerDisconnectError(err))
                    .{ .closed = {} }
                else
                    self.failed(err);
                return .{ .ok = data.len };
            },
            .callback => |callback| {
                const retained = if (callback.retain_context) |retain|
                    retain(callback.context)
                else
                    true;
                if (!retained) return .{ .closed = {} };
                defer if (callback.retain_context != null) {
                    if (callback.release_context) |release| {
                        release(callback.context);
                    }
                };
                return callback.write(callback.context, data);
            },
            .closed => return .{ .closed = {} },
        }
    }

    /// Create an output stream backed by a growable buffer.
    pub fn toBuffer() OutputStream {
        return .{ .sink = .{ .buffer = .empty } };
    }

    /// Create an output stream that writes to a host file descriptor
    /// (e.g. real stdout/stderr). The fd is borrowed; the stream does
    /// not close it on `deinit`.
    pub fn toFd(fd: std.posix.fd_t) OutputStream {
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .sink = .{ .fd = .{
            .fd = fd,
            .suppress_sigpipe = fd_io.sigpipeHasDefaultAction(),
            .may_block = stdio_kind.needsPoll(io, .{ .handle = fd, .flags = .{ .nonblocking = false } }),
        } } };
    }

    /// Create an output stream that writes to a host file at the given
    /// offset. If `append` is true, each write seeks to end-of-file
    /// first. The `file` value is borrowed; the stream does not close
    /// it on `deinit`. When `sync_on_flush` is true, `flush()` calls
    /// `file.sync()` to persist host-side buffers (#181).
    pub fn toHostFile(file: std.Io.File, offset: u64, append: bool, sync_on_flush: bool) OutputStream {
        return .{ .sink = .{ .host_file = .{
            .file = file,
            .offset = offset,
            .append = append,
            .sync_on_flush = sync_on_flush,
        } } };
    }

    /// Create an output stream backed by a TCP connection fd.
    /// The fd is borrowed; the stream does not close it.
    pub fn toTcpStream(fd: std.posix.fd_t) OutputStream {
        return .{ .sink = .{ .tcp_stream = fd } };
    }

    /// Create an output stream backed by a TLS server connection (#609).
    /// The `*tls.Connection` is borrowed; the stream does not close it.
    pub fn toTlsConn(conn: *tls.Connection) OutputStream {
        return .{ .sink = .{ .tls = conn } };
    }

    pub fn toCallback(callback: CallbackSink) OutputStream {
        return .{ .sink = .{ .callback = callback } };
    }

    /// Flush any host-side buffering. For host-file sinks with
    /// `sync_on_flush` set, this issues `file.sync()` so writes
    /// reach stable storage. Buffer / fd / closed sinks are no-ops.
    pub fn flush(self: *OutputStream) StreamResult {
        if (self.ended) return .closed;
        return self.noteFailure(self.flushSink());
    }

    fn flushSink(self: *OutputStream) StreamResult {
        switch (self.sink) {
            .host_file => |*hf| {
                if (!hf.sync_on_flush) return .{ .ok = 0 };
                const io = std.Io.Threaded.global_single_threaded.io();
                hf.file.sync(io) catch |err| return self.failed(err);
                return .{ .ok = 0 };
            },
            .closed => return .{ .closed = {} },
            else => return .{ .ok = 0 },
        }
    }

    /// Get the buffer contents (only valid for buffer-backed streams).
    pub fn getBufferContents(self: *const OutputStream) []const u8 {
        return switch (self.sink) {
            .buffer => |b| b.items,
            else => &.{},
        };
    }

    pub fn deinit(self: *OutputStream, allocator: std.mem.Allocator) void {
        switch (self.sink) {
            .buffer => |*b| b.deinit(allocator),
            else => {},
        }
    }
};

// ── Stream result ───────────────────────────────────────────────────────────

pub const StreamResult = union(enum) {
    ok: usize,
    closed,
    err: StreamError,
};

pub const StreamError = enum {
    would_block,
    broken_pipe,
    io_error,
    cancelled,
};

/// Result of attempting the Linux zero-copy stream transfer. `unsupported`
/// means no bytes moved and the caller may safely use its buffered path.
pub const SpliceResult = union(enum) {
    ok: usize,
    closed,
    unsupported,
    err: StreamError,
};

pub const SpliceMode = enum {
    nonblocking,
    blocking,
};

const LinuxSpliceEndpoint = struct {
    fd: std.posix.fd_t,
    offset: ?*u64 = null,
    suppress_sigpipe: bool = false,
};

fn linuxInputSpliceEndpoint(stream: *InputStream) ?LinuxSpliceEndpoint {
    return switch (stream.source) {
        .fd => |fd| .{ .fd = fd },
        .host_file => |*hf| .{ .fd = hf.file.handle, .offset = &hf.offset },
        .tcp_stream => |fd| .{ .fd = fd },
        else => null,
    };
}

fn linuxOutputSpliceEndpoint(stream: *OutputStream) ?LinuxSpliceEndpoint {
    return switch (stream.sink) {
        .fd => |sink| .{
            .fd = sink.fd,
            .suppress_sigpipe = sink.suppress_sigpipe,
        },
        .host_file => |*hf| .{ .fd = hf.file.handle, .offset = &hf.offset },
        .tcp_stream => |fd| .{
            .fd = fd,
            .suppress_sigpipe = fd_io.sigpipeHasDefaultAction(),
        },
        else => null,
    };
}

fn linuxIsPipe(fd: std.posix.fd_t) bool {
    const linux = std.os.linux;
    return linux.errno(linux.fcntl(fd, linux.F.GETPIPE_SZ, 0)) == .SUCCESS;
}

const LinuxReady = enum {
    ready,
    not_ready,
    err,
};

fn linuxFdReady(fd: std.posix.fd_t, events: i16, timeout_ms: i32) LinuxReady {
    var fds = [_]std.posix.pollfd{.{
        .fd = fd,
        .events = events,
        .revents = 0,
    }};
    const n = std.posix.poll(&fds, timeout_ms) catch return .err;
    if (n == 0) return .not_ready;
    const invalid: i16 = @intCast(std.c.POLL.NVAL);
    if ((fds[0].revents & invalid) != 0) return .err;
    const ready_events = events |
        @as(i16, @intCast(std.c.POLL.ERR)) |
        @as(i16, @intCast(std.c.POLL.HUP));
    return if ((fds[0].revents & ready_events) != 0) .ready else .not_ready;
}

fn linuxSpliceReady(in_fd: std.posix.fd_t, out_fd: std.posix.fd_t, timeout_ms: i32) LinuxReady {
    const write_ready = linuxFdReady(out_fd, @intCast(std.c.POLL.OUT), timeout_ms);
    if (write_ready != .ready) return write_ready;
    return linuxFdReady(in_fd, @intCast(std.c.POLL.IN), timeout_ms);
}

pub const sigpipe_test_state = fd_io.sigpipe_test_state;

/// Try Linux `splice(2)` for descriptor-backed streams. Nonblocking mode is
/// restricted to pipe-to-pipe transfers because `SPLICE_F_NONBLOCK` does not
/// guarantee nonblocking I/O on a non-pipe endpoint. The transfer is limited
/// to one successful syscall, matching the short-read behavior of `read`.
pub fn splice(src: *InputStream, dst: *OutputStream, len: usize, mode: SpliceMode) SpliceResult {
    if (src.source == .closed or dst.isClosed()) return .closed;
    if (len == 0) return .{ .ok = 0 };
    if (comptime builtin.os.tag != .linux) return .unsupported;

    const in = linuxInputSpliceEndpoint(src) orelse return .unsupported;
    const out = linuxOutputSpliceEndpoint(dst) orelse return .unsupported;
    const in_is_pipe = linuxIsPipe(in.fd);
    const out_is_pipe = linuxIsPipe(out.fd);

    if (mode == .nonblocking) {
        if (!in_is_pipe or !out_is_pipe) return .unsupported;
    }

    if (dst.sink == .host_file and dst.sink.host_file.append) {
        const io = std.Io.Threaded.global_single_threaded.io();
        dst.sink.host_file.offset = dst.sink.host_file.file.length(io) catch |err| {
            _ = dst.noteFailure(dst.failed(err));
            return .{ .err = .io_error };
        };
    }

    if (in.offset != null and in.offset.?.* > std.math.maxInt(i64)) return .unsupported;
    if (out.offset != null and out.offset.?.* > std.math.maxInt(i64)) return .unsupported;

    var in_offset: i64 = if (in.offset) |offset| @intCast(offset.*) else 0;
    var out_offset: i64 = if (out.offset) |offset| @intCast(offset.*) else 0;
    const in_offset_arg: usize = if (in.offset != null) @intFromPtr(&in_offset) else 0;
    const out_offset_arg: usize = if (out.offset != null) @intFromPtr(&out_offset) else 0;
    const linux = std.os.linux;
    const splice_f_nonblock: usize = 2;

    while (true) {
        const rc = fd_io.linuxSigpipeOperation(.{ .splice = .{
            .in_fd = in.fd,
            .in_offset_arg = in_offset_arg,
            .out_fd = out.fd,
            .out_offset_arg = out_offset_arg,
            .len = len,
            .flags = if (mode == .nonblocking) splice_f_nonblock else 0,
        } }, out.suppress_sigpipe);
        switch (linux.errno(rc)) {
            .SUCCESS => {
                const n: usize = @intCast(rc);
                if (n == 0) {
                    src.reportEnd();
                    return .closed;
                }
                if (in.offset) |offset| offset.* = @intCast(in_offset);
                if (out.offset) |offset| offset.* = @intCast(out_offset);
                return .{ .ok = n };
            },
            .INTR => continue,
            .PIPE => {
                dst.ended = true;
                return .closed;
            },
            .AGAIN => switch (mode) {
                .nonblocking => return .{ .ok = 0 },
                .blocking => switch (linuxSpliceReady(in.fd, out.fd, -1)) {
                    .ready => continue,
                    .not_ready => unreachable,
                    .err => return .unsupported,
                },
            },
            // Either splice(2) cannot handle this pair of endpoints, or one of
            // them fails. It transferred nothing, so buffered I/O is still
            // safe, and it knows which side has failed.
            else => return .unsupported,
        }
    }
}

// ── wasi:io/poll — pollable ─────────────────────────────────────────────────

/// A pollable resource — represents an async readiness notification.
pub const Pollable = struct {
    source: PollSource,

    pub const PollSource = union(enum) {
        /// Ready when a timer expires.
        timer: u64, // absolute monotonic nanoseconds
        /// Ready when an input stream has data.
        input_stream: *InputStream,
        /// Ready when an output stream can accept data.
        output_stream: *OutputStream,
        /// Always ready.
        immediate,
    };

    /// Check if this pollable is currently ready.
    pub fn isReady(self: *const Pollable) bool {
        return switch (self.source) {
            .timer => |deadline| blk: {
                const core = @import("core.zig");
                break :blk core.MonotonicClock.now() >= deadline;
            },
            .input_stream => |s| switch (s.source) {
                .buffer => |b| b.pos < b.data.len,
                .closed => true,
                else => false,
            },
            .output_stream => |s| switch (s.sink) {
                .buffer, .callback => true,
                .closed => true,
                else => false,
            },
            .immediate => true,
        };
    }
};

/// Poll a list of pollables. Returns the indices of ready pollables.
pub fn poll(pollables: []const *Pollable, out: []u32) u32 {
    var count: u32 = 0;
    for (pollables, 0..) |p, i| {
        if (p.isReady()) {
            if (count < out.len) {
                out[count] = @intCast(i);
                count += 1;
            }
        }
    }
    return count;
}

// ── Tests ───────────────────────────────────────────────────────────────────

test "InputStream: read from buffer" {
    var stream = InputStream.fromBuffer("hello");
    var buf: [10]u8 = undefined;
    const r = stream.read(&buf);
    try std.testing.expectEqual(@as(usize, 5), r.ok);
    try std.testing.expectEqualSlices(u8, "hello", buf[0..5]);

    // Second read returns closed
    const r2 = stream.read(&buf);
    try std.testing.expect(r2 == .closed);
}

test "OutputStream: write to buffer" {
    var stream = OutputStream.toBuffer();
    defer stream.deinit(std.testing.allocator);

    const r = stream.write("world", std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 5), r.ok);
    try std.testing.expectEqualSlices(u8, "world", stream.getBufferContents());
}

test "OutputStream: write to fd writes through to peer (#474)" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    if (comptime @import("builtin").os.tag == .linux) {
        const linux = std.os.linux;
        var fds: [2]i32 = undefined;
        if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(fds[0]);
        defer _ = linux.close(fds[1]);

        var stream = OutputStream.toFd(fds[1]);
        const r = stream.write("hello", std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 5), r.ok);

        var buf: [16]u8 = undefined;
        const n = try std.posix.read(fds[0], &buf);
        try std.testing.expectEqualSlices(u8, "hello", buf[0..n]);
    }
}

test "OutputStream: nonblocking pipe write waits until all bytes are written" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{ .NONBLOCK = true })) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);

    const Reader = struct {
        fd: i32,
        total: usize = 0,
        failed: bool = false,

        fn run(self: *@This()) void {
            var buf: [512]u8 = undefined;
            while (self.total < 1024 * 1024) {
                const rc = linux.read(self.fd, &buf, buf.len);
                switch (linux.errno(rc)) {
                    .SUCCESS => {
                        if (rc == 0) return;
                        self.total += @intCast(rc);
                    },
                    .INTR, .AGAIN => {},
                    else => {
                        self.failed = true;
                        return;
                    },
                }
                _ = linux.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
            }
        }
    };
    var reader = Reader{ .fd = fds[0] };
    const thread = try std.Thread.spawn(.{}, Reader.run, .{&reader});
    var joined = false;
    defer if (!joined) {
        _ = linux.close(fds[1]);
        thread.join();
    };

    var stream = OutputStream.toFd(fds[1]);
    var data: [1024 * 1024]u8 = @splat('x');
    const result = stream.write(&data, std.testing.allocator);
    thread.join();
    joined = true;
    try std.testing.expectEqual(data.len, result.ok);
    try std.testing.expect(!reader.failed);
    try std.testing.expectEqual(data.len, reader.total);
}

test "OutputStream: cancellation ends a nonblocking pipe wait" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    var fds: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&fds, .{ .NONBLOCK = true })) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);

    var fill: [4096]u8 = @splat('f');
    while (linux.errno(linux.write(fds[1], &fill, fill.len)) == .SUCCESS) {}
    var cancelled = std.atomic.Value(bool).init(false);
    const Canceller = struct {
        fn run(flag: *std.atomic.Value(bool)) void {
            _ = linux.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
            flag.store(true, .release);
        }
    };
    const thread = try std.Thread.spawn(.{}, Canceller.run, .{&cancelled});
    defer thread.join();

    var stream = OutputStream.toFd(fds[1]);
    try std.testing.expectEqual(
        StreamResult{ .err = .cancelled },
        stream.writeCancellable("x", std.testing.allocator, &cancelled),
    );
}

test "OutputStream: a blocking write into a pipe or socket nobody reads ends when cancelled" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    sigpipe_test_state.mutex.lock();
    defer sigpipe_test_state.mutex.unlock();
    fd_io.resetSigpipeDispositionForTesting();

    const Canceller = struct {
        cancelled: std.atomic.Value(bool) = .init(false),
        done: std.atomic.Value(bool) = .init(false),
        forced: bool = false,
        reader: i32,

        fn run(self: *@This()) void {
            _ = linux.nanosleep(&.{ .sec = 0, .nsec = 20 * std.time.ns_per_ms }, null);
            self.cancelled.store(true, .release);
            var waited: usize = 0;
            while (!self.done.load(.acquire) and waited < 500) : (waited += 1)
                _ = linux.nanosleep(&.{ .sec = 0, .nsec = 10 * std.time.ns_per_ms }, null);
            // A write that still waits is released by closing the reader.
            self.forced = !self.done.load(.acquire);
            _ = linux.close(self.reader);
        }
    };
    const data = try std.testing.allocator.alloc(u8, 16 << 20);
    defer std.testing.allocator.free(data);
    @memset(data, 'x');

    for ([_]bool{ false, true }) |socket| {
        var fds: [2]i32 = undefined;
        const rc = if (socket)
            linux.socketpair(linux.AF.UNIX, linux.SOCK.STREAM, 0, &fds)
        else
            linux.pipe2(&fds, .{});
        if (linux.errno(rc) != .SUCCESS) return error.SkipZigTest;
        const writer = if (socket) fds[0] else fds[1];
        defer _ = linux.close(writer);
        var canceller = Canceller{ .reader = if (socket) fds[1] else fds[0] };
        var stream: OutputStream = if (socket) .toTcpStream(writer) else .toFd(writer);
        const thread = try std.Thread.spawn(.{}, Canceller.run, .{&canceller});
        const result = stream.writeCancellable(data, std.testing.allocator, &canceller.cancelled);
        canceller.done.store(true, .release);
        thread.join();
        errdefer std.debug.print("socket: {}\n", .{socket});
        try std.testing.expect(!canceller.forced);
        try std.testing.expectEqual(StreamResult{ .err = .cancelled }, result);
    }
}

test "OutputStream: write to fd returns closed when peer closed (#474)" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    if (comptime @import("builtin").os.tag == .linux) {
        const linux = std.os.linux;
        sigpipe_test_state.mutex.lock();
        defer sigpipe_test_state.mutex.unlock();
        var fds: [2]i32 = undefined;
        if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
        _ = linux.close(fds[0]); // close read-end first
        defer _ = linux.close(fds[1]);

        // Ignore SIGPIPE so the write surfaces as EPIPE instead of killing
        // the test process.
        var act: linux.Sigaction = .{
            .handler = .{ .handler = linux.SIG.IGN },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        var oact: linux.Sigaction = undefined;
        std.posix.sigaction(linux.SIG.PIPE, &act, &oact);
        defer {
            std.posix.sigaction(linux.SIG.PIPE, &oact, null);
            fd_io.resetSigpipeDispositionForTesting();
        }
        fd_io.resetSigpipeDispositionForTesting();

        var stream = OutputStream.toFd(fds[1]);
        const r = stream.write("hello", std.testing.allocator);
        try std.testing.expect(r == .closed);
    }
}

test "InputStream: read from fd returns bytes written by peer (#474)" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    if (comptime @import("builtin").os.tag == .linux) {
        const linux = std.os.linux;
        var fds: [2]i32 = undefined;
        if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(fds[0]);
        defer _ = linux.close(fds[1]);

        // Preload bytes into the pipe write-end via the raw syscall
        // (std.posix has no `write` wrapper in 0.16).
        _ = linux.write(fds[1], "world", 5);

        var stream = InputStream.fromFd(fds[0]);
        var buf: [16]u8 = undefined;
        const r = stream.read(&buf);
        try std.testing.expectEqual(@as(usize, 5), r.ok);
        try std.testing.expectEqualSlices(u8, "world", buf[0..5]);
    }
}

test "InputStream: read from fd returns closed at EOF (#474)" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    if (comptime @import("builtin").os.tag == .linux) {
        const linux = std.os.linux;
        var fds: [2]i32 = undefined;
        if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(fds[0]);
        _ = linux.close(fds[1]); // close write-end → next read sees EOF

        var stream = InputStream.fromFd(fds[0]);
        var buf: [16]u8 = undefined;
        const r = stream.read(&buf);
        try std.testing.expect(r == .closed);
    }
}

test "a connection that is reset fails, and one that is closed ends" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const net = std.Io.net;
    var any: net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
    var server = try net.IpAddress.listen(&any, io, .{ .mode = .stream, .protocol = .tcp });
    defer server.deinit(io);
    const Kind = enum { fd, tcp };
    for ([_]bool{ true, false }) |reset| for (std.enums.values(Kind)) |kind| for ([_]bool{ true, false }) |reads| {
        errdefer std.debug.print("reset: {}, {t}, reads: {}\n", .{ reset, kind, reads });
        const connection = try net.IpAddress.connect(&server.socket.address, io, .{ .mode = .stream, .protocol = .tcp });
        const fd = connection.socket.handle;
        defer connection.close(io);
        const peer = try server.accept(io);
        if (reset) {
            const linger = extern struct { on: c_int, seconds: c_int }{ .on = 1, .seconds = 0 };
            try std.posix.setsockopt(peer.socket.handle, std.posix.SOL.SOCKET, std.posix.SO.LINGER, std.mem.asBytes(&linger));
        }
        peer.close(io);

        var in: InputStream = if (kind == .fd) .fromFd(fd) else .fromTcpStream(fd);
        var out: OutputStream = if (kind == .fd) .toFd(fd) else .toTcpStream(fd);
        defer out.deinit(std.testing.allocator);
        // The peer answers the first write after its close with a reset, which
        // can come back after later writes have been accepted (macOS).
        var first: ?StreamResult = null;
        if (!reset and !reads) for (0..1000) |_| {
            const result = out.write("x", std.testing.allocator);
            if (result != .ok) {
                first = result;
                break;
            }
            try io.sleep(.fromMilliseconds(1), .awake);
        };
        in.waitReadable(null);
        var buffer: [4]u8 = undefined;
        // After a reset, write(2) fails with EPIPE on macOS and the BSDs, so
        // there the stream ends; reading reports the reset everywhere.
        const write_ends = comptime builtin.os.tag.isBSD();
        const expected: StreamResult = if (reset and (reads or !write_ends)) .{ .err = .io_error } else .closed;
        const results = [_]StreamResult{ expected, .closed };
        if (first) |result| try std.testing.expectEqual(expected, result);
        for (results[@intFromBool(first != null)..]) |result| {
            if (reads)
                try std.testing.expectEqual(result, in.read(&buffer))
            else
                try std.testing.expectEqual(result, out.write("x", std.testing.allocator));
        }
        if (expected == .err) try std.testing.expectEqual(error.ConnectionResetByPeer, if (reads) in.cause else out.cause);
    };
}

test "splice: Linux pipe fast path honors requested length (#616 A2)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var source_fds: [2]i32 = undefined;
        var dest_fds: [2]i32 = undefined;
        if (linux.errno(linux.pipe2(&source_fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(source_fds[0]);
        defer _ = linux.close(source_fds[1]);
        if (linux.errno(linux.pipe2(&dest_fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(dest_fds[0]);
        defer _ = linux.close(dest_fds[1]);

        try std.testing.expectEqual(.SUCCESS, linux.errno(linux.write(source_fds[1], "abcdef", 6)));

        var src = InputStream.fromFd(source_fds[0]);
        var dst = OutputStream.toFd(dest_fds[1]);
        const result = splice(&src, &dst, 3, .blocking);
        try std.testing.expectEqual(@as(usize, 3), result.ok);

        var buf: [8]u8 = undefined;
        const dest_n = linux.read(dest_fds[0], &buf, buf.len);
        try std.testing.expectEqual(.SUCCESS, linux.errno(dest_n));
        try std.testing.expectEqualStrings("abc", buf[0..dest_n]);

        const source_n = linux.read(source_fds[0], &buf, buf.len);
        try std.testing.expectEqual(.SUCCESS, linux.errno(source_n));
        try std.testing.expectEqualStrings("def", buf[0..source_n]);
    }
}

test "splice: Linux pipe EOF reports closed (#616 A2)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var source_fds: [2]i32 = undefined;
        var dest_fds: [2]i32 = undefined;
        if (linux.errno(linux.pipe2(&source_fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(source_fds[0]);
        _ = linux.close(source_fds[1]);
        if (linux.errno(linux.pipe2(&dest_fds, .{})) != .SUCCESS) return error.SkipZigTest;
        defer _ = linux.close(dest_fds[0]);
        defer _ = linux.close(dest_fds[1]);

        var src = InputStream.fromFd(source_fds[0]);
        var dst = OutputStream.toFd(dest_fds[1]);
        try std.testing.expect(splice(&src, &dst, 16, .blocking) == .closed);
    }
}

test "splice: Linux regular files request safe fallback (#616 A2)" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    if (comptime builtin.os.tag == .linux) {
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();

        const source_file = try tmp.dir.createFile(io, "source", .{ .read = true });
        defer source_file.close(io);
        try source_file.writePositionalAll(io, "payload", 0);
        const dest_file = try tmp.dir.createFile(io, "dest", .{ .read = true });
        defer dest_file.close(io);

        var src = InputStream.fromHostFile(source_file, 0);
        var dst = OutputStream.toHostFile(dest_file, 0, false, false);
        try std.testing.expect(splice(&src, &dst, 7, .blocking) == .unsupported);
        try std.testing.expectEqual(@as(u64, 0), src.source.host_file.offset);
        try std.testing.expectEqual(@as(u64, 0), dst.sink.host_file.offset);
    }
}

test "Pollable: immediate is always ready" {
    const p = Pollable{ .source = .immediate };
    try std.testing.expect(p.isReady());
}

test "Pollable: timer in past is ready" {
    const p = Pollable{ .source = .{ .timer = 0 } };
    try std.testing.expect(p.isReady());
}

test "poll: returns ready indices" {
    var p1 = Pollable{ .source = .immediate };
    var p2 = Pollable{ .source = .{ .timer = std.math.maxInt(u64) } }; // far future
    var p3 = Pollable{ .source = .immediate };
    const pollables = [_]*Pollable{ &p1, &p2, &p3 };
    var out: [4]u32 = undefined;
    const count = poll(&pollables, &out);
    try std.testing.expectEqual(@as(u32, 2), count);
    try std.testing.expectEqual(@as(u32, 0), out[0]);
    try std.testing.expectEqual(@as(u32, 2), out[1]);
}

test "InputStream.readCancellable: cancels blocking idle pipe" {
    if (comptime builtin.os.tag != .linux or builtin.single_threaded) return error.SkipZigTest;
    const linux = std.os.linux;
    var fds: [2]std.posix.fd_t = undefined;
    if (linux.errno(linux.pipe2(&fds, .{})) != .SUCCESS) return error.SkipZigTest;
    defer _ = linux.close(fds[0]);
    defer _ = linux.close(fds[1]);

    var cancel_flag = std.atomic.Value(bool).init(false);
    const Ctx = struct {
        flag: *std.atomic.Value(bool),
        fn run(ctx: *@This()) void {
            const io = std.testing.io;
            io.sleep(.fromMilliseconds(40), .awake) catch {};
            ctx.flag.store(true, .release);
        }
    };
    var ctx = Ctx{ .flag = &cancel_flag };
    const t = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
    defer t.join();

    var stream = InputStream.fromFd(fds[0]);
    var buf: [16]u8 = undefined;
    const res = stream.readCancellable(&buf, &cancel_flag);
    try std.testing.expectEqual(StreamResult{ .err = .cancelled }, res);
}

test "InputStream.readCancellable: cancels a Windows pipe read" {
    if (comptime builtin.os.tag != .windows or builtin.single_threaded)
        return error.SkipZigTest;

    const windows = std.os.windows;
    const TestApi = struct {
        extern "kernel32" fn CreatePipe(
            read: *windows.HANDLE,
            write: *windows.HANDLE,
            attributes: ?*windows.SECURITY_ATTRIBUTES,
            size: windows.DWORD,
        ) callconv(.winapi) windows.BOOL;
        extern "kernel32" fn WriteFile(
            file: windows.HANDLE,
            buffer: *const anyopaque,
            length: windows.DWORD,
            written: ?*windows.DWORD,
            overlapped: ?*anyopaque,
        ) callconv(.winapi) windows.BOOL;
        extern "kernel32" fn Sleep(milliseconds: windows.DWORD) callconv(.winapi) void;
    };

    var read = windows.INVALID_HANDLE_VALUE;
    var write = windows.INVALID_HANDLE_VALUE;
    try std.testing.expect(TestApi.CreatePipe(&read, &write, null, 0).toBool());
    defer windows.CloseHandle(read);
    defer windows.CloseHandle(write);

    var cancel_flag = std.atomic.Value(bool).init(false);
    const Canceller = struct {
        flag: *std.atomic.Value(bool),
        fn run(self: *@This()) void {
            TestApi.Sleep(40);
            self.flag.store(true, .release);
        }
    };
    const FallbackWriter = struct {
        handle: windows.HANDLE,
        fn run(self: *@This()) void {
            TestApi.Sleep(500);
            var written: windows.DWORD = 0;
            const byte = "x";
            _ = TestApi.WriteFile(
                self.handle,
                byte.ptr,
                1,
                &written,
                null,
            );
        }
    };
    var canceller = Canceller{ .flag = &cancel_flag };
    var fallback = FallbackWriter{ .handle = write };
    const cancel_thread = try std.Thread.spawn(.{}, Canceller.run, .{&canceller});
    defer cancel_thread.join();
    const fallback_thread = try std.Thread.spawn(
        .{},
        FallbackWriter.run,
        .{&fallback},
    );
    defer fallback_thread.join();

    var stream = InputStream.fromFd(read);
    var buf: [16]u8 = undefined;
    const res = stream.readCancellable(&buf, &cancel_flag);
    try std.testing.expectEqual(StreamResult{ .err = .cancelled }, res);
}

test "InputStream.readCancellable: Windows disk reads stay direct" {
    if (comptime builtin.os.tag != .windows) return error.SkipZigTest;

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "input", .{ .read = true });
    defer file.close(io);
    try std.testing.expect(!windows_poll.readNeedsWorker(file.handle));
}

test "InputStream: a request of length 0 is not the end" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    const linux = std.os.linux;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "ab", .data = "ab" });
    const file = try tmp.dir.openFile(testing.io, "ab", .{});
    defer file.close(testing.io);
    var pipe: [2]i32 = undefined;
    try testing.expectEqual(.SUCCESS, linux.errno(linux.pipe2(&pipe, .{})));
    defer _ = linux.close(pipe[0]);
    var pair: [2]i32 = undefined;
    try testing.expectEqual(.SUCCESS, linux.errno(linux.socketpair(linux.AF.UNIX, linux.SOCK.STREAM, 0, &pair)));
    defer _ = linux.close(pair[0]);
    for ([_]i32{ pipe[1], pair[1] }) |peer| {
        try testing.expectEqual(2, linux.write(peer, "ab", 2));
        _ = linux.close(peer);
    }

    var sources = [_]InputStream{ .fromBuffer("ab"), .fromHostFile(file, 0), .fromTcpStream(pair[0]), .fromFd(pipe[0]), .fromBuffer("ab") };
    sources[4].is_stdin = true;
    var nothing: [0]u8 = .{};
    var buf: [8]u8 = undefined;
    for (&sources) |*source| {
        errdefer std.debug.print("source {s}\n", .{@tagName(source.source)});
        try testing.expectEqual(StreamResult{ .ok = 0 }, source.read(&nothing));
        try testing.expectEqual(StreamResult{ .ok = 2 }, source.read(&buf));
        source.waitReadable(null);
        try testing.expectEqual(StreamResult{ .ok = 0 }, source.read(&nothing));
        for (0..2) |_| {
            try testing.expectEqual(StreamResult.closed, source.read(&buf));
            const after: StreamResult = if (source.is_stdin) .{ .ok = 0 } else .closed;
            try testing.expectEqual(after, source.read(&nothing));
        }
    }
    var closed: InputStream = .{ .source = .closed };
    try testing.expectEqual(StreamResult.closed, closed.read(&nothing));
}

test "InputStream.waitReadable: waits for data and leaves it" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    const linux = std.os.linux;
    const Writer = struct {
        fd: i32,
        written: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            _ = linux.nanosleep(&.{ .sec = 0, .nsec = 50 * std.time.ns_per_ms }, null);
            self.written.store(true, .release);
            _ = linux.write(self.fd, "a", 1);
        }
    };
    var pipe: [2]i32 = undefined;
    try testing.expectEqual(.SUCCESS, linux.errno(linux.pipe2(&pipe, .{})));
    defer for (pipe) |fd| {
        _ = linux.close(fd);
    };
    var stream = InputStream.fromFd(pipe[0]);
    var nothing: [0]u8 = .{};
    try testing.expectEqual(StreamResult{ .ok = 0 }, stream.read(&nothing));
    var cancelled: std.atomic.Value(bool) = .init(true);
    stream.waitReadable(&cancelled);

    var writer = Writer{ .fd = pipe[1] };
    const thread = try std.Thread.spawn(.{}, Writer.run, .{&writer});
    defer thread.join();
    stream.waitReadable(null);
    try testing.expect(writer.written.load(.acquire));
    var buf: [4]u8 = undefined;
    try testing.expectEqual(StreamResult{ .ok = 1 }, stream.read(&buf));
}
