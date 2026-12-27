//! The accept loop of `zamr serve` and the connection it serves.

const std = @import("std");
const builtin = @import("builtin");
const adapter_mod = @import("wasi_cli_adapter.zig");
const core_backend = @import("core_backend.zig");
const ctypes_root = @import("types.zig");
const component_loader = @import("loader.zig");
const http_close = @import("http_close.zig");
const http_poller = @import("http_poller.zig");
const http_shutdown = @import("http_shutdown.zig");
const HttpInstance = @import("http_instance.zig").HttpInstance;
const streams = @import("../wasi/preview2/streams.zig");

const Allocator = std.mem.Allocator;
const ComponentInstance = @import("instance.zig").ComponentInstance;
const WasiCliAdapter = adapter_mod.WasiCliAdapter;
const ServeHttpOptions = adapter_mod.ServeHttpOptions;
const HttpsTlsConfig = adapter_mod.HttpsTlsConfig;
const TlsServerConn = adapter_mod.TlsServerConn;
const HttpConnectionInterrupt = adapter_mod.HttpConnectionInterrupt;
const findHttpIncomingHandlerExportName = adapter_mod.findHttpIncomingHandlerExportName;
const findHttpIncomingHandlerExportNameP3 = adapter_mod.findHttpIncomingHandlerExportNameP3;

pub fn serveHttpComponentBytes(
    data: []const u8,
    allocator: Allocator,
    adapter: *WasiCliAdapter,
    options: ServeHttpOptions,
    opts: core_backend.Options,
) anyerror!void {
    // #918: the byte-loading path blocks SIGINT/SIGTERM before decoding the
    // component. Manifest-backed callers enter `serveLoadedHttpComponent`
    // with an already parsed component and block there instead. The real
    // handler is installed and the signals are unblocked immediately before
    // the accept loop (`http_shutdown.arm`).
    if (options.max_requests == null) http_shutdown.blockSignals();
    const component_storage = allocator.create(ctypes_root.Component) catch return error.OutOfMemory;
    defer allocator.destroy(component_storage);
    component_storage.* = component_loader.load(data, allocator) catch return error.LoadFailed;
    return serveLoadedHttpComponent(component_storage, allocator, adapter, options, opts);
}

pub fn serveLoadedHttpComponent(
    component: *const ctypes_root.Component,
    allocator: Allocator,
    adapter: *WasiCliAdapter,
    options: ServeHttpOptions,
    opts: core_backend.Options,
) anyerror!void {
    // #918: the byte-loading path already blocked SIGINT/SIGTERM before
    // decoding. Manifest-backed and direct callers block for the first time
    // here, before instance creation. The real async-signal-safe handler is
    // installed and the signals are unblocked right before the accept loop by
    // `http_shutdown.arm`;
    // `http_shutdown.disarm` tears the waker down on the normal control-flow
    // path once the loop unwinds. The handler only sets an atomic flag and
    // writes one byte to the waker pipe; every teardown step (listener
    // close, `inst.deinit`, arena / allocator cleanup) runs here, never
    // inside the handler. Skipped for the finite-`max_requests` unit-test
    // mode (no signals) and on Windows (no POSIX signal APIs).
    const serve_forever = options.max_requests == null;
    if (serve_forever) http_shutdown.blockSignals();
    defer if (serve_forever) http_shutdown.disarm();

    adapter.http_request_fuel = options.request_fuel;
    adapter.http_request_timeout_ms = options.request_timeout_ms;
    var served_instance = try HttpInstance.init(component, adapter, options, opts);
    defer served_instance.deinit(adapter);

    // Prefer the P3 (`@0.3.x`) export when present; fall back to the
    // legacy 0.2 dispatch otherwise. The P3 path goes through
    // `serveOneHttpConnectionP3` → `dispatchHttpHandlerP3` (async-lifted
    // `result<response, error-code>`); the 0.2 path uses the
    // `response-outparam`-based ABI. (#570)
    const handler_name_p3 = (try findHttpIncomingHandlerExportNameP3(component, served_instance.inst, allocator));
    const handler_name = handler_name_p3 orelse
        ((try findHttpIncomingHandlerExportName(component, served_instance.inst, allocator)) orelse
            return error.NoIncomingHandlerExport);
    defer allocator.free(handler_name);
    const dispatch_p3 = handler_name_p3 != null;

    const io = std.Io.Threaded.global_single_threaded.io();
    // Exclusive bind: leave `reuse_address` at its `false` default so a
    // second zamr started on the same port fails with `AddressInUse`
    // rather than silently joining a SO_REUSEPORT pool (stdlib's
    // `reuse_address` flag sets both SO_REUSEADDR *and* SO_REUSEPORT on
    // POSIX). The kernel briefly holds the port in TIME_WAIT for a few
    // seconds after a clean shutdown; that's the intended trade-off.
    var server = std.Io.net.IpAddress.listen(&options.listen_address, io, .{
        .kernel_backlog = 128,
    }) catch |err| switch (err) {
        error.AddressInUse => return error.AddressInUse,
        else => return error.ListenFailed,
    };
    defer server.deinit(io);

    // HTTPS termination (#583 follow-up / #609). When the caller supplied a
    // parsed `HttpsTlsConfig`, each accepted connection is wrapped in a
    // server-side TLS handshake (via the `cataggar/tls.zig` dependency)
    // before HTTP/1.1 is served over the encrypted stream — see
    // `serveOneHttpConnectionP3`. When null, the listener serves plaintext
    // HTTP/1.1 (the PR #580 + #595 path).
    const url_scheme: []const u8 = if (options.tls_config != null) "https" else "http";

    if (options.announce_listening) {
        // `server.socket.address` carries the kernel-resolved port
        // (matches what `getsockname(2)` would report). Emit two
        // distinct lines:
        //   - stdout: `Listening on <ip:port>` (legacy CLI feedback,
        //     used by non-suite drivers / humans).
        //   - stderr: `<scheme>://<host>:<port>` (wasi-testsuite
        //     `TestCaseRunner.get_http_server` scans stderr's first
        //     line for the `http://` prefix; without this the
        //     `http-service` fixture fails on `do_request`). (#570)
        var buf: [192]u8 = undefined;
        const stdout_line = std.fmt.bufPrint(&buf, "Listening on {f}\n", .{server.socket.address}) catch buf[0..0];
        var stdout_file = std.Io.File.stdout();
        stdout_file.writeStreamingAll(io, stdout_line) catch {};

        var stderr_buf: [192]u8 = undefined;
        const stderr_line = std.fmt.bufPrint(&stderr_buf, "{s}://{f}\n", .{ url_scheme, server.socket.address }) catch stderr_buf[0..0];
        var stderr_file = std.Io.File.stderr();
        stderr_file.writeStreamingAll(io, stderr_line) catch {};
    }

    // Install the SIGINT/SIGTERM handler and unblock the signals now, once
    // the listener is up and all of startup's signal manipulation is done
    // — the wasi-testsuite `http-service` fixture issues
    // `{ "type": "kill", "signal": "SIGINT" }` followed by
    // `{ "type": "wait" }` (default exit_code 0). Without a portable
    // handler the default disposition is process-terminate with a
    // non-zero signal status (observed as `Popen` `-2` on macOS, #918),
    // which the runner reports as a failure. `http_shutdown.arm` also
    // unblocks the signals blocked at startup, so a SIGINT that raced the
    // JIT compile is delivered to the handler right here; the accept loop
    // below then observes the flag / self-pipe and shuts down cleanly.
    if (serve_forever) http_shutdown.arm();

    // Connections that wait for a request are the poller's; this thread serves
    // their requests one at a time.
    var poller: http_poller.Poller = .init(adapter.allocator, &server, .{
        .mode = options.connection_mode orelse http_poller.Options.default_mode,
        .whole_connections = options.tls_config != null,
        .idle_ms = adapter_mod.http_p3_keep_alive_idle_ms,
        .stop_fd = if (http_shutdown.waker) |w| w.read_fd else null,
    });
    poller.start() catch return error.AcceptFailed;
    defer poller.deinit();
    defer poller.stop();

    // The reader's buffer of this thread; a connection's own belongs to the poller.
    var scratch: std.ArrayListUnmanaged(u8) = .empty;
    defer scratch.deinit(adapter.allocator);
    var served: usize = 0;
    while (poller.next()) |conn| {
        poller.finish(conn, serveTurn(adapter, served_instance.inst, handler_name, dispatch_p3, conn, &scratch, options.tls_config));
        // Until there is a new instance, every request is answered with an error.
        if (served_instance.inst.hasTrapped()) {
            if (HttpInstance.init(component, adapter, options, opts)) |fresh| {
                served_instance.deinit(adapter);
                served_instance = fresh;
            } else |err| std.log.warn("cannot replace the trapped component instance: {s}", .{@errorName(err)});
        }
        served += 1;
        if (options.max_requests) |max| if (served >= max) break;
    }
}

/// Serve the next request of `conn`, or with TLS the whole connection.
/// `scratch` holds what the reader reads, so that this thread allocates and
/// frees its blocks itself.
fn serveTurn(
    adapter: *WasiCliAdapter,
    inst: *ComponentInstance,
    handler_name: []const u8,
    p3: bool,
    conn: *http_poller.Conn,
    scratch: *std.ArrayListUnmanaged(u8),
    tls_config: ?*HttpsTlsConfig,
) http_poller.End {
    if (tls_config != null) {
        const unread = if (p3)
            serveOneHttpConnectionP3(adapter, inst, handler_name, conn.stream, tls_config)
        else
            serveOneHttpConnectionWithTls(adapter, inst, handler_name, conn.stream, tls_config);
        return if (unread) .close_unread else .close;
    }
    var interrupt_ctx = HttpAcceptedInterruptContext{ .stream = conn.stream, .io = std.Io.Threaded.global_single_threaded.io() };
    const interrupt = HttpConnectionInterrupt{ .context = &interrupt_ctx, .callback = &interruptAcceptedHttpConnection };
    var input = streams.InputStream.fromTcpStream(conn.stream.socket.handle);
    input.read_timeout_ms = adapter_mod.http_p3_keep_alive_idle_ms;
    var output = streams.OutputStream.toTcpStream(conn.stream.socket.handle);
    scratch.clearRetainingCapacity();
    scratch.appendSlice(adapter.allocator, conn.pending()) catch return .close_unread;
    conn.buf.clearRetainingCapacity();
    conn.pos = 0;
    var reader: WasiCliAdapter.BufferedLineReader = .{
        .allocator = adapter.allocator,
        .stream = &input,
        .buf = scratch.*,
        .preface_checked = conn.requests != 0,
    };
    const keep = adapter.serveHttpTurn(inst, handler_name, p3, &reader, &output, interrupt);
    scratch.* = reader.buf;
    conn.requests += 1;
    const end: http_poller.End = if (keep) .keep else if (reader.unread()) .close_unread else .close;
    // Bytes of the next requests go back to the connection.
    if (keep) conn.buf.appendSlice(adapter.allocator, reader.buf.items[reader.pos..]) catch return .close_unread;
    if (scratch.capacity > 256 * 1024) scratch.clearAndFree(adapter.allocator);
    return end;
}

pub fn serveOneHttpConnection(
    adapter: *WasiCliAdapter,
    inst: *ComponentInstance,
    handler_name: []const u8,
    accepted: std.Io.net.Stream,
) void {
    _ = serveOneHttpConnectionWithTls(adapter, inst, handler_name, accepted, null);
}

/// Whether the client sent more than was read, see `http_close.close`.
pub fn serveOneHttpConnectionWithTls(
    adapter: *WasiCliAdapter,
    inst: *ComponentInstance,
    handler_name: []const u8,
    accepted: std.Io.net.Stream,
    tls_config: ?*HttpsTlsConfig,
) bool {
    defer adapter.cleanupHttpResources();
    var unread = true;

    const io = std.Io.Threaded.global_single_threaded.io();
    var interrupt_ctx = HttpAcceptedInterruptContext{
        .stream = accepted,
        .io = io,
    };
    const interrupt = HttpConnectionInterrupt{
        .context = &interrupt_ctx,
        .callback = &interruptAcceptedHttpConnection,
    };

    if (tls_config) |cfg| {
        var tconn: TlsServerConn = .{};
        tconn.handshake(accepted, cfg) catch return unread;
        defer tconn.conn.close() catch {};
        var input = streams.InputStream.fromTlsConn(&tconn.conn);
        input.read_timeout_ms = adapter_mod.http_p3_keep_alive_idle_ms;
        input.tls_fd = accepted.socket.handle;
        var output = streams.OutputStream.toTlsConn(&tconn.conn);
        adapter.serveOneHttpConnectionStreamInterruptible(
            inst,
            handler_name,
            &input,
            &output,
            interrupt,
            &unread,
        );
        return unread;
    }

    var input = streams.InputStream.fromTcpStream(accepted.socket.handle);
    input.read_timeout_ms = adapter_mod.http_p3_keep_alive_idle_ms;
    var output = streams.OutputStream.toTcpStream(accepted.socket.handle);
    adapter.serveOneHttpConnectionStreamInterruptible(
        inst,
        handler_name,
        &input,
        &output,
        interrupt,
        &unread,
    );
    return unread;
}

const HttpAcceptedInterruptContext = struct {
    stream: std.Io.net.Stream,
    io: std.Io,
};

fn interruptAcceptedHttpConnection(ctx_opaque: ?*anyopaque) void {
    const ctx: *HttpAcceptedInterruptContext =
        @ptrCast(@alignCast(ctx_opaque.?));
    ctx.stream.shutdown(ctx.io, .both) catch {};
}

/// P3 (`@0.3.x`) variant of `serveOneHttpConnection`. Dispatches
/// `wasi:http/incoming-handler@0.3.0.handle` through the async-lifted
/// canonical ABI and writes the resulting `result<response,
/// error-code>` back to the socket. Connection is closed by the
/// caller (`defer accepted.close(io)` in `serveLoadedHttpComponent`)
/// once this function returns. Honors HTTP/1.1 keep-alive — the
/// inner `serveOneHttpConnectionP3Stream` loops over multiple
/// requests until a `Connection: close` is negotiated, the client
/// closes cleanly, or `SO_RCVTIMEO` fires. (#570 / #583 A5)
///
/// When `tls_config` is non-null, the connection is first upgraded to a
/// server-side TLS session (HTTPS termination, #609); the HTTP/1.1 parser
/// then runs unchanged over the decrypted stream. A failed handshake closes
/// the connection (the TLS library has already emitted an alert).
pub fn serveOneHttpConnectionP3(
    adapter: *WasiCliAdapter,
    inst: *ComponentInstance,
    handler_name: []const u8,
    accepted: std.Io.net.Stream,
    tls_config: ?*HttpsTlsConfig,
) bool {
    var unread = true;
    const io = std.Io.Threaded.global_single_threaded.io();
    var interrupt_ctx = HttpAcceptedInterruptContext{
        .stream = accepted,
        .io = io,
    };
    const interrupt = HttpConnectionInterrupt{
        .context = &interrupt_ctx,
        .callback = &interruptAcceptedHttpConnection,
    };

    if (tls_config) |cfg| {
        // `TlsServerConn` must be pinned (the TLS connection holds pointers
        // into its reader/writer), so build it in place on this frame and
        // never move it. ~50 KiB of record buffers live here for the
        // duration of the connection.
        var tconn: TlsServerConn = .{};
        tconn.handshake(accepted, cfg) catch return unread;
        // Best-effort `close_notify` on the way out.
        defer tconn.conn.close() catch {};
        var input = streams.InputStream.fromTlsConn(&tconn.conn);
        input.read_timeout_ms = adapter_mod.http_p3_keep_alive_idle_ms;
        input.tls_fd = accepted.socket.handle;
        var output = streams.OutputStream.toTlsConn(&tconn.conn);
        adapter.serveOneHttpConnectionP3StreamInterruptible(
            inst,
            handler_name,
            &input,
            &output,
            interrupt,
            &unread,
        );
        return unread;
    }

    var input = streams.InputStream.fromTcpStream(accepted.socket.handle);
    input.read_timeout_ms = adapter_mod.http_p3_keep_alive_idle_ms;
    var output = streams.OutputStream.toTcpStream(accepted.socket.handle);
    adapter.serveOneHttpConnectionP3StreamInterruptible(
        inst,
        handler_name,
        &input,
        &output,
        interrupt,
        &unread,
    );
    return unread;
}
