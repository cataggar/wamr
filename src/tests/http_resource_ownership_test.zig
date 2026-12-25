const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const support = wamr.http_test_support;
const message_ends = wamr.http_message_ends;

const Allocator = std.mem.Allocator;
const ComponentInstance = wamr.component_instance.ComponentInstance;
const ImportBinding = wamr.component_instance.ImportBinding;
const InterfaceValue = wamr.canonical_abi.InterfaceValue;
const WasiCliAdapter = wamr.wasi_cli_adapter.WasiCliAdapter;
const none = InterfaceValue{ .option_val = .{ .is_some = false, .payload = null } };

const Fixture = struct {
    adapter: WasiCliAdapter,
    instance: ComponentInstance,
    providers: std.StringHashMapUnmanaged(ImportBinding) = .empty,
    allocator: Allocator,

    fn init(self: *Fixture, allocator: Allocator) !void {
        self.* = .{
            .adapter = .init(allocator),
            .instance = support.testInstance(allocator),
            .allocator = allocator,
        };
        errdefer self.deinit();
        try self.adapter.populateWasiHttpTypesP3(
            &self.providers,
            "wasi:http/types@0.3.2",
        );
        try self.adapter.populateWasiHttpTypes(
            &self.providers,
            "wasi:http/types@0.2.6",
        );
        try self.adapter.populateWasiHttpClientP3(
            &self.providers,
            "wasi:http/client@0.3.2",
        );
    }

    fn deinit(self: *Fixture) void {
        self.providers.deinit(self.allocator);
        support.deinitTestInstance(&self.instance);
        self.adapter.deinit();
    }

    fn call(
        self: *Fixture,
        name: []const u8,
        args: []const InterfaceValue,
        results: []InterfaceValue,
    ) !void {
        return self.callInterface(
            "wasi:http/types@0.3.2",
            name,
            args,
            results,
        );
    }

    fn callInterface(
        self: *Fixture,
        interface: []const u8,
        name: []const u8,
        args: []const InterfaceValue,
        results: []InterfaceValue,
    ) !void {
        const host = self.providers.get(
            interface,
        ).?.host_instance;
        const function = host.members.get(name).?.func;
        try function.call.?(
            function.context,
            &self.instance,
            args,
            results,
            self.allocator,
        );
    }

    fn fields(self: *Fixture) !u32 {
        var result: [1]InterfaceValue = undefined;
        try self.call("[constructor]fields", &.{}, &result);
        return result[0].handle;
    }

    fn trailers(self: *Fixture) !u32 {
        const handle = self.instance.allocAsyncHandle();
        try self.instance.futures.put(self.allocator, handle, .{
            .state = .ready,
            .write_closed = true,
        });
        return handle;
    }

    fn body(self: *Fixture) !u32 {
        const handle = self.instance.allocAsyncHandle();
        try self.instance.streams.put(self.allocator, handle, .{});
        return handle;
    }

    /// Fields with one entry.
    fn fieldsWith(self: *Fixture, name: []const u8, value: []const u8) !u32 {
        const entries = try self.allocator.create(wamr.wasi_cli_adapter.HttpFields);
        entries.* = .{};
        errdefer {
            entries.deinit(self.allocator);
            self.allocator.destroy(entries);
        }
        const entry_name = try self.allocator.dupe(u8, name);
        const entry_value = self.allocator.dupe(u8, value) catch |err| {
            self.allocator.free(entry_name);
            return err;
        };
        entries.entries.append(self.allocator, .{ .name = entry_name, .value = entry_value }) catch |err| {
            self.allocator.free(entry_name);
            self.allocator.free(entry_value);
            return err;
        };
        return self.adapter.http_fields_table.publish(entries);
    }

    /// A trailers future that a guest wrote `ok(some(fields))` into.
    fn trailersWith(self: *Fixture, trailer_fields: u32) !u32 {
        const payload = try self.allocator.alloc(u8, 40);
        errdefer self.allocator.free(payload);
        @memset(payload, 0);
        payload[8] = 1;
        std.mem.writeInt(u32, payload[12..16], wamr.canonical_abi.encodeResourceWireAbi(trailer_fields), .little);
        const handle = self.instance.allocAsyncHandle();
        try self.instance.futures.put(self.allocator, handle, .{
            .state = .ready,
            .write_closed = true,
            .payload = payload,
        });
        return handle;
    }

    /// Whether a lookup of request options would get their claim at once.
    fn optionsClaimFree(self: *Fixture, handle: u32) bool {
        var lease = self.adapter.http_request_options_p3.acquire(handle).?;
        defer lease.release();
        const options = lease.value().*;
        if (!options.operation_claim.tryAcquire()) return false;
        options.operation_claim.release();
        return true;
    }

    fn directoryBytes(self: *Fixture) usize {
        return self.adapter.http_fields_table.directoryBytes() +
            self.adapter.http_requests_p3.directoryBytes() +
            self.adapter.http_responses_p3.directoryBytes() +
            self.adapter.http_request_options_p3.directoryBytes() +
            self.instance.futures.directoryBytes() +
            self.instance.streams.directoryBytes();
    }

    fn dropFields(self: *Fixture, handle: u32) !void {
        try self.call(
            "[resource-drop]fields",
            &.{.{ .handle = handle }},
            &.{},
        );
    }

    fn oneRequest(self: *Fixture) !void {
        const headers = try self.fields();
        var option_result: [1]InterfaceValue = undefined;
        try self.call("[constructor]request-options", &.{}, &option_result);
        const options = option_result[0].handle;
        var options_value = InterfaceValue{ .handle = options };
        const trailers_handle = try self.trailers();
        var new_result: [1]InterfaceValue = undefined;
        try self.call("[static]request.new", &.{
            .{ .handle = headers },
            .{ .option_val = .{ .is_some = false, .payload = null } },
            .{ .handle = trailers_handle },
            .{ .option_val = .{
                .is_some = true,
                .payload = &options_value,
            } },
        }, &new_result);
        defer new_result[0].deinit(self.allocator);
        const request = new_result[0].tuple_val[0].handle;
        const transmission = new_result[0].tuple_val[1].handle;

        var child: [1]InterfaceValue = undefined;
        try self.call(
            "[method]request.get-headers",
            &.{.{ .handle = request }},
            &child,
        );
        try std.testing.expect(child[0].handle != headers);
        try self.dropFields(child[0].handle);
        try std.testing.expectEqual(
            @as(usize, 1),
            self.adapter.http_fields_table.publishedCount(),
        );
        try self.call(
            "[method]request.get-options",
            &.{.{ .handle = request }},
            &child,
        );
        const option_clone = child[0].option_val.payload.?.handle;
        try std.testing.expect(option_clone != options);
        child[0].deinit(self.allocator);
        try self.call(
            "[resource-drop]request-options",
            &.{.{ .handle = option_clone }},
            &.{},
        );
        try std.testing.expectEqual(
            @as(usize, 1),
            self.adapter.http_request_options_p3.publishedCount(),
        );
        try self.call(
            "[method]request.get-headers",
            &.{.{ .handle = request }},
            &child,
        );
        try self.dropFields(child[0].handle);
        try std.testing.expectEqual(
            @as(usize, 1),
            self.adapter.http_fields_table.publishedCount(),
        );
        try self.call(
            "[method]request.get-options",
            &.{.{ .handle = request }},
            &child,
        );
        const second_option_clone = child[0].option_val.payload.?.handle;
        child[0].deinit(self.allocator);
        try self.call(
            "[resource-drop]request-options",
            &.{.{ .handle = second_option_clone }},
            &.{},
        );

        var consumed: [1]InterfaceValue = undefined;
        try self.call("[static]request.consume-body", &.{
            .{ .handle = request },
            .{ .handle = transmission },
        }, &consumed);
        defer consumed[0].deinit(self.allocator);
        _ = self.instance.streams.remove(
            consumed[0].tuple_val[0].handle,
        );
        message_ends.closeFutureEnd(
            &self.instance,
            consumed[0].tuple_val[1].handle,
            .readable,
        );
    }

    fn oneResponse(self: *Fixture) !void {
        const headers = try self.fields();
        const trailers_handle = try self.trailers();
        var created: [1]InterfaceValue = undefined;
        try self.call("[static]response.new", &.{
            .{ .handle = headers },
            .{ .option_val = .{ .is_some = false, .payload = null } },
            .{ .handle = trailers_handle },
        }, &created);
        defer created[0].deinit(self.allocator);
        const response = created[0].tuple_val[0].handle;
        const transmission = created[0].tuple_val[1].handle;

        var child: [1]InterfaceValue = undefined;
        try self.call(
            "[method]response.get-headers",
            &.{.{ .handle = response }},
            &child,
        );
        try std.testing.expect(child[0].handle != headers);
        try self.dropFields(child[0].handle);
        try self.call(
            "[method]response.get-headers",
            &.{.{ .handle = response }},
            &child,
        );
        try self.dropFields(child[0].handle);
        var consumed: [1]InterfaceValue = undefined;
        try self.call("[static]response.consume-body", &.{
            .{ .handle = response },
            .{ .handle = transmission },
        }, &consumed);
        defer consumed[0].deinit(self.allocator);
        _ = self.instance.streams.remove(
            consumed[0].tuple_val[0].handle,
        );
        message_ends.closeFutureEnd(
            &self.instance,
            consumed[0].tuple_val[1].handle,
            .readable,
        );
    }

    fn oneDroppedRequest(self: *Fixture) !void {
        const headers = try self.fields();
        const body_handle = try self.body();
        var body_value = InterfaceValue{ .handle = body_handle };
        const trailers_handle = try self.trailers();
        var created: [1]InterfaceValue = undefined;
        try self.call("[static]request.new", &.{
            .{ .handle = headers },
            .{ .option_val = .{ .is_some = true, .payload = &body_value } },
            .{ .handle = trailers_handle },
            .{ .option_val = .{ .is_some = false, .payload = null } },
        }, &created);
        defer created[0].deinit(self.allocator);
        const request = created[0].tuple_val[0].handle;
        const transmission = created[0].tuple_val[1].handle;
        try self.call(
            "[resource-drop]request",
            &.{.{ .handle = request }},
            &.{},
        );
        message_ends.closeFutureEnd(
            &self.instance,
            transmission,
            .readable,
        );
    }

    fn oneDroppedResponse(self: *Fixture) !void {
        const headers = try self.fields();
        const body_handle = try self.body();
        var body_value = InterfaceValue{ .handle = body_handle };
        const trailers_handle = try self.trailers();
        var created: [1]InterfaceValue = undefined;
        try self.call("[static]response.new", &.{
            .{ .handle = headers },
            .{ .option_val = .{ .is_some = true, .payload = &body_value } },
            .{ .handle = trailers_handle },
        }, &created);
        defer created[0].deinit(self.allocator);
        const response = created[0].tuple_val[0].handle;
        const transmission = created[0].tuple_val[1].handle;
        try self.call(
            "[resource-drop]response",
            &.{.{ .handle = response }},
            &.{},
        );
        message_ends.closeFutureEnd(
            &self.instance,
            transmission,
            .readable,
        );
    }
};

test "component resource safety: P3 HTTP ownership stays bounded" {
    var counting = support.CountingAllocator{
        .parent = std.testing.allocator,
    };
    const allocator = counting.allocator();
    var fixture: Fixture = undefined;
    try fixture.init(allocator);
    defer fixture.deinit();

    for (0..256) |_| {
        try fixture.oneRequest();
        try fixture.oneResponse();
        try fixture.oneDroppedRequest();
        try fixture.oneDroppedResponse();
    }

    // With WASI threads, a handle slot whose generations are used up is not
    // reused, so the handle directories grow slowly.
    const warm = counting.bytes_in_use - fixture.directoryBytes();
    for (0..2048) |_| {
        try fixture.oneRequest();
        try fixture.oneResponse();
        try fixture.oneDroppedRequest();
        try fixture.oneDroppedResponse();
    }
    try std.testing.expectEqual(warm, counting.bytes_in_use - fixture.directoryBytes());
    try std.testing.expectEqual(
        @as(usize, 0),
        fixture.adapter.http_requests_p3.publishedCount(),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        fixture.adapter.http_responses_p3.publishedCount(),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        fixture.adapter.http_request_options_p3.publishedCount(),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        fixture.instance.streams.count(),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        fixture.instance.futures.count(),
    );
}

test "component resource safety: dropped trailer futures release unclaimed fields" {
    var fixture: Fixture = undefined;
    try fixture.init(std.testing.allocator);
    defer fixture.deinit();

    for ([_]bool{ false, true }) |take| {
        var fields_result: [1]InterfaceValue = undefined;
        try fixture.callInterface(
            "wasi:http/types@0.2.6",
            "[constructor]fields",
            &.{},
            &fields_result,
        );
        const fields = fields_result[0].handle;
        const future = try fixture.allocator.create(
            wamr.wasi_cli_adapter.FutureTrailers,
        );
        future.* = .{ .trailers_handle = fields };
        const future_handle = try fixture.adapter.http_future_trailers.publish(
            future,
        );
        if (take) {
            var result: [1]InterfaceValue = undefined;
            try fixture.callInterface(
                "wasi:http/types@0.2.6",
                "[method]future-trailers.get",
                &.{.{ .handle = future_handle }},
                &result,
            );
            result[0].deinit(fixture.allocator);
        }
        try fixture.callInterface(
            "wasi:http/types@0.2.6",
            "[resource-drop]future-trailers",
            &.{.{ .handle = future_handle }},
            &.{},
        );
        try std.testing.expectEqual(
            take,
            fixture.adapter.http_fields_table.contains(fields),
        );
        if (take) try fixture.dropFields(fields);
    }
}

test "component resource safety: outgoing bodies release unclaimed trailers" {
    var fixture: Fixture = undefined;
    try fixture.init(std.testing.allocator);
    defer fixture.deinit();

    const body = try fixture.allocator.create(
        wamr.wasi_cli_adapter.OutgoingBody,
    );
    body.* = .{};
    const body_handle = try fixture.adapter.http_outgoing_bodies.publish(body);
    const trailers = try fixture.allocator.create(
        wamr.wasi_cli_adapter.HttpFields,
    );
    trailers.* = .{};
    const trailers_handle = try fixture.adapter.http_fields_table.publish(
        trailers,
    );
    var trailers_value = InterfaceValue{ .handle = trailers_handle };
    var result: [1]InterfaceValue = undefined;
    try fixture.callInterface(
        "wasi:http/types@0.2.6",
        "[static]outgoing-body.finish",
        &.{
            .{ .handle = body_handle },
            .{ .option_val = .{
                .is_some = true,
                .payload = &trailers_value,
            } },
        },
        &result,
    );
    defer result[0].deinit(fixture.allocator);
    try std.testing.expect(
        !fixture.adapter.http_outgoing_bodies.contains(body_handle),
    );
    try std.testing.expect(
        !fixture.adapter.http_fields_table.contains(trailers_handle),
    );
}

test "component resource safety: P3 client send consumes its request" {
    var fixture: Fixture = undefined;
    try fixture.init(std.testing.allocator);
    defer fixture.deinit();

    const headers = try fixture.fields();
    const trailers = try fixture.trailers();
    var created: [1]InterfaceValue = undefined;
    try fixture.call("[static]request.new", &.{
        .{ .handle = headers },
        .{ .option_val = .{ .is_some = false, .payload = null } },
        .{ .handle = trailers },
        .{ .option_val = .{ .is_some = false, .payload = null } },
    }, &created);
    defer created[0].deinit(fixture.allocator);
    var result: [1]InterfaceValue = undefined;
    try fixture.callInterface(
        "wasi:http/client@0.3.2",
        "send",
        &.{created[0].tuple_val[0]},
        &result,
    );
    defer result[0].deinit(fixture.allocator);
    try std.testing.expectEqual(
        @as(usize, 0),
        fixture.adapter.http_requests_p3.publishedCount(),
    );
    message_ends.closeFutureEnd(
        &fixture.instance,
        created[0].tuple_val[1].handle,
        .readable,
    );
    message_ends.closeFutureEnd(
        &fixture.instance,
        result[0].handle,
        .readable,
    );
}

test "component resource safety: option clones have a claim of their own" {
    var fixture: Fixture = undefined;
    try fixture.init(std.testing.allocator);
    defer fixture.deinit();

    var result: [1]InterfaceValue = undefined;
    try fixture.call("[constructor]request-options", &.{}, &result);
    var options = result[0];
    var five = InterfaceValue{ .u64 = 5 };
    try fixture.call("[method]request-options.set-connect-timeout", &.{
        options,
        .{ .option_val = .{ .is_some = true, .payload = &five } },
    }, &result);
    try std.testing.expect(result[0].result_val.is_ok);
    var created: [1]InterfaceValue = undefined;
    try fixture.call("[static]request.new", &.{
        .{ .handle = try fixture.fields() },
        none,
        .{ .handle = try fixture.trailers() },
        .{ .option_val = .{ .is_some = true, .payload = &options } },
    }, &created);
    defer created[0].deinit(fixture.allocator);
    const request = created[0].tuple_val[0];

    try fixture.call("[method]request.get-options", &.{request}, &result);
    const immutable = result[0].option_val.payload.?.*;
    result[0].deinit(fixture.allocator);
    // A clone whose claim is taken makes every later lookup wait for ever.
    try std.testing.expect(fixture.optionsClaimFree(immutable.handle));
    try fixture.call("[method]request-options.clone", &.{immutable}, &result);
    const mutable = result[0];
    try std.testing.expect(fixture.optionsClaimFree(mutable.handle));
    for ([_]InterfaceValue{ immutable, mutable }, [_]bool{ false, true }) |clone, settable| {
        var seven = InterfaceValue{ .u64 = 7 };
        try fixture.call("[method]request-options.set-connect-timeout", &.{
            clone,
            .{ .option_val = .{ .is_some = true, .payload = &seven } },
        }, &result);
        try std.testing.expectEqual(settable, result[0].result_val.is_ok);
        result[0].deinit(fixture.allocator);
        try fixture.call("[method]request-options.get-connect-timeout", &.{clone}, &result);
        try std.testing.expectEqual(
            @as(u64, if (settable) 7 else 5),
            result[0].option_val.payload.?.u64,
        );
        result[0].deinit(fixture.allocator);
        try fixture.call("[resource-drop]request-options", &.{clone}, &.{});
    }
    try fixture.call("[resource-drop]request", &.{request}, &.{});
    message_ends.closeFutureEnd(&fixture.instance, created[0].tuple_val[1].handle, .readable);
    try std.testing.expectEqual(@as(usize, 0), fixture.adapter.http_request_options_p3.publishedCount());
}

/// Answers one request that has the trailer `x-request: 1` with a body and the
/// trailer `x-response: 2`.
const TrailerServer = struct {
    server: std.Io.net.Server,
    authority_buffer: [32]u8 = undefined,
    authority: []const u8 = "",
    thread: ?std.Thread = null,
    got_trailer: std.atomic.Value(bool) = .init(false),

    fn start(self: *TrailerServer) !void {
        const io = std.testing.io;
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        self.* = .{ .server = try loopback.listen(io, .{}) };
        errdefer self.server.deinit(io);
        self.authority = try std.fmt.bufPrint(&self.authority_buffer, "127.0.0.1:{d}", .{self.server.socket.address.ip4.port});
        self.thread = try std.Thread.spawn(.{}, serve, .{self});
    }

    fn serve(self: *TrailerServer) void {
        const io = std.testing.io;
        const stream = self.server.accept(io) catch return;
        defer stream.close(io);
        var buffer: [4096]u8 = undefined;
        var reader = stream.reader(io, &buffer);
        while (std.mem.indexOf(u8, reader.interface.buffered(), "x-request: 1\r\n\r\n") == null)
            reader.interface.fillMore() catch return;
        self.got_trailer.store(true, .release);
        var writer = stream.writer(io, &.{});
        writer.interface.writeAll("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n" ++
            "1\r\na\r\n0\r\nx-response: 2\r\n\r\n") catch {};
    }

    fn stop(self: *TrailerServer) void {
        const io = std.testing.io;
        if (self.thread) |thread| thread.join();
        self.server.deinit(io);
    }
};

test "component resource safety: trailer fields end with their unread future" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var fixture: Fixture = undefined;
    try fixture.init(std.testing.allocator);
    defer fixture.deinit();
    try fixture.adapter.setSocketsAllowList(&.{"127.0.0.0/8"});

    // A request with trailers that nobody sends.
    const unsent = try fixture.fieldsWith("x-request", "1");
    var created: [1]InterfaceValue = undefined;
    try fixture.call("[static]request.new", &.{
        .{ .handle = try fixture.fields() },
        none,
        .{ .handle = try fixture.trailersWith(unsent) },
        none,
    }, &created);
    defer created[0].deinit(fixture.allocator);
    try fixture.call("[resource-drop]request", &.{created[0].tuple_val[0]}, &.{});
    message_ends.closeFutureEnd(&fixture.instance, created[0].tuple_val[1].handle, .readable);
    try std.testing.expect(!fixture.adapter.http_fields_table.contains(unsent));

    // A sent request, whose response the guest drops, or consumes and then drops
    // the trailers future without reading it.
    for ([_]bool{ false, true }) |consume| {
        errdefer std.debug.print("consume {}\n", .{consume});
        var server: TrailerServer = undefined;
        try server.start();
        defer server.stop();
        const sent = try fixture.fieldsWith("x-request", "1");
        const transmission = fixture.instance.allocAsyncHandle();
        try fixture.instance.futures.put(fixture.allocator, transmission, .{});
        const request = try fixture.allocator.create(wamr.wasi_cli_adapter.HttpRequestP3);
        request.* = .{
            .scheme_disc = 0,
            .authority = try fixture.allocator.dupe(u8, server.authority),
            .headers_handle = try fixture.fields(),
            .headers_table = &fixture.adapter.http_fields_table,
            .trailers_future_handle = try fixture.trailersWith(sent),
            .transmission_future_handle = transmission,
            .host_ends = .{ .owner = &fixture.instance, .transmission = .writable },
        };
        const request_handle = try fixture.adapter.http_requests_p3.publish(request);
        var result: [1]InterfaceValue = undefined;
        try fixture.callInterface("wasi:http/client@0.3.2", "send", &.{.{ .handle = request_handle }}, &result);
        const future = result[0].handle;
        support.drainPending(&fixture.adapter, &fixture.instance, future, 5000);
        const settled = support.decodeClientSend(fixture.instance.futures.getPtr(future).?.payload.?);
        try std.testing.expect(settled.is_ok);
        try std.testing.expect(server.got_trailer.load(.acquire));
        // The host took the request trailers over when it sent them.
        try std.testing.expect(!fixture.adapter.http_fields_table.contains(sent));
        const response = InterfaceValue{ .handle = settled.payload };
        if (consume) {
            var parts: [1]InterfaceValue = undefined;
            try fixture.call("[static]response.consume-body", &.{
                response,
                .{ .handle = try fixture.trailers() },
            }, &parts);
            defer parts[0].deinit(fixture.allocator);
            _ = fixture.instance.streams.remove(parts[0].tuple_val[0].handle);
            message_ends.closeFutureEnd(&fixture.instance, parts[0].tuple_val[1].handle, .readable);
        } else try fixture.call("[resource-drop]response", &.{response}, &.{});
        message_ends.closeFutureEnd(&fixture.instance, future, .readable);
        message_ends.closeFutureEnd(&fixture.instance, transmission, .readable);
        try std.testing.expectEqual(@as(usize, 0), fixture.adapter.http_fields_table.publishedCount());
        try std.testing.expectEqual(@as(usize, 0), fixture.instance.futures.count());
        try std.testing.expectEqual(@as(usize, 0), fixture.instance.streams.count());
    }
}

const send_wasm = @embedFile("resource_release_send");

/// A server that never answers. With `full`, its queue is full and it accepts
/// nothing, so that a new connection waits for an answer to its first packet.
const SilentServer = struct {
    server: std.Io.net.Server,
    authority_buffer: [32]u8 = undefined,
    authority: []const u8 = "",
    thread: ?std.Thread = null,
    queued: ?std.Io.net.Stream = null,
    accepted: std.atomic.Value(bool) = .init(false),
    closed: std.atomic.Value(bool) = .init(false),

    fn start(self: *SilentServer, full: bool) !void {
        const io = std.testing.io;
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        self.* = .{ .server = try loopback.listen(io, .{ .kernel_backlog = if (full) 0 else 8 }) };
        errdefer self.server.deinit(io);
        self.authority = try std.fmt.bufPrint(&self.authority_buffer, "127.0.0.1:{d}", .{self.server.socket.address.ip4.port});
        // Linux queues one connection beyond a backlog of zero.
        if (full)
            self.queued = try self.server.socket.address.connect(io, .{ .mode = .stream })
        else
            self.thread = try std.Thread.spawn(.{}, serve, .{self});
    }

    fn serve(self: *SilentServer) void {
        const io = std.testing.io;
        const stream = self.server.accept(io) catch return;
        defer stream.close(io);
        self.accepted.store(true, .release);
        var buffer: [256]u8 = undefined;
        var reader = stream.reader(io, &buffer);
        _ = reader.interface.discardRemaining() catch {};
        self.closed.store(true, .release);
    }

    /// Whether the client closed the connection that it opened, within a second.
    fn sawClose(self: *SilentServer) !bool {
        for (0..1000) |_| {
            if (self.closed.load(.acquire)) return self.accepted.load(.acquire);
            try std.testing.io.sleep(.fromMilliseconds(1), .awake);
        }
        return false;
    }

    fn stop(self: *SilentServer) void {
        const io = std.testing.io;
        if (self.thread) |thread| {
            if (!self.accepted.load(.acquire)) {
                if (self.server.socket.address.connect(io, .{ .mode = .stream })) |stream| stream.close(io) else |_| {}
            }
            thread.join();
        }
        if (self.queued) |stream| stream.close(io);
        self.server.deinit(io);
    }
};

/// `send.wasm` with an adapter that lets it reach the loopback interface.
const Sender = struct {
    adapter: WasiCliAdapter,
    arena: std.heap.ArenaAllocator,
    component: *wamr.component_types.Component = undefined,
    arguments: [3][]const u8,

    fn init(self: *Sender, authority: []const u8, mode: []const u8) !void {
        const gpa = std.testing.allocator;
        self.* = .{ .adapter = .init(gpa), .arena = .init(gpa), .arguments = .{ "send.wasm", authority, mode } };
        errdefer self.deinit();
        try self.adapter.setSocketsAllowList(&.{"127.0.0.0/8"});
        self.adapter.setArguments(&self.arguments);
        self.component = try self.arena.allocator().create(wamr.component_types.Component);
        self.component.* = try wamr.component_loader.load(send_wasm, self.arena.allocator());
    }

    fn deinit(self: *Sender) void {
        self.adapter.deinit();
        self.arena.deinit();
    }

    fn run(self: *Sender, options: wamr.component_core_backend.Options) wamr.wasi_cli_adapter.RunComponentError!wamr.wasi_cli_adapter.RunOutcome {
        return wamr.wasi_cli_adapter.runLoadedComponentP3(self.component, std.testing.allocator, &self.adapter, options);
    }

    fn pending(self: *Sender) usize {
        return self.adapter.pending_http_fetches_p3.publishedCount();
    }
};

test "component resource safety: a run ends its requests before its instance" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    for ([_][]const u8{ "r", "e", "t" }) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode});
        var server: SilentServer = undefined;
        try server.start(false);
        defer server.stop();
        var sender: Sender = undefined;
        try sender.init(server.authority, mode);
        defer sender.deinit();
        const outcome = sender.run(.{});
        switch (mode[0]) {
            'r' => try std.testing.expect((try outcome).is_ok),
            'e' => try std.testing.expectEqual(@as(?u32, 0), (try outcome).exit_code),
            else => try std.testing.expectError(error.Trap, outcome),
        }
        try std.testing.expectEqual(@as(usize, 0), sender.pending());
        try std.testing.expect(try server.sawClose());
    }
}

test "component resource safety: the end of a run interrupts a connect or read that waits" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    for ([_]bool{ false, true }) |full| {
        // Other systems answer a connection to a full queue at once.
        if (full and builtin.os.tag != .linux) continue;
        errdefer std.debug.print("full queue {}\n", .{full});
        var server: SilentServer = undefined;
        try server.start(full);
        defer server.stop();
        var sender: Sender = undefined;
        try sender.init(server.authority, "w");
        defer sender.deinit();
        const io = std.testing.io;
        const started = std.Io.Clock.Timestamp.now(io, .awake);
        try std.testing.expectError(error.ExecutionTimedOut, sender.run(.{ .timeout_ms = 200 }));
        const elapsed = started.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
        try std.testing.expectEqual(@as(usize, 0), sender.pending());
        if (!full) try std.testing.expect(try server.sawClose());
        // The server would make it wait for ever.
        try std.testing.expect(elapsed < 2000);
    }
}

/// `wamr serve` with `send.wasm` for one request, in a thread.
const Serve = struct {
    sender: *Sender,
    address: std.Io.net.IpAddress,
    result: anyerror!void = {},

    fn run(self: *Serve) void {
        self.result = wamr.wasi_cli_adapter.serveLoadedHttpComponent(
            self.sender.component,
            std.testing.allocator,
            &self.sender.adapter,
            .{ .listen_address = self.address, .max_requests = 1 },
            .{},
        );
    }
};

fn httpGet(address: std.Io.net.IpAddress, allocator: Allocator) ![]u8 {
    const io = std.testing.io;
    const stream = for (0..500) |_| {
        break address.connect(io, .{ .mode = .stream }) catch {
            try io.sleep(.fromMilliseconds(10), .awake);
            continue;
        };
    } else return error.ServerNotListening;
    defer stream.close(io);
    var writer = stream.writer(io, &.{});
    try writer.interface.writeAll("GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    var buffer: [256]u8 = undefined;
    var reader = stream.reader(io, &buffer);
    return reader.interface.allocRemaining(allocator, .limited(4096));
}

test "component resource safety: serve ends the requests of an instance before the instance" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    for ([_][]const u8{ "r", "e", "t" }) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode});
        var server: SilentServer = undefined;
        try server.start(false);
        defer server.stop();
        var sender: Sender = undefined;
        try sender.init(server.authority, mode);
        defer sender.deinit();
        const io = std.testing.io;
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        var probe = try loopback.listen(io, .{});
        var serve = Serve{ .sender = &sender, .address = probe.socket.address };
        probe.deinit(io);
        const thread = try std.Thread.spawn(.{}, Serve.run, .{&serve});
        const response = httpGet(serve.address, std.testing.allocator);
        thread.join();
        try serve.result;
        const text = try response;
        defer std.testing.allocator.free(text);
        try std.testing.expect(std.mem.startsWith(u8, text, "HTTP/1.1 5"));
        try std.testing.expectEqual(@as(usize, 0), sender.pending());
        try std.testing.expect(try server.sawClose());
    }
}
