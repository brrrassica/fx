//! The OpenCode Go provider. OpenCode Go speaks the OpenAI Chat Completions
//! protocol at `https://opencode.ai/inference/go/v1`, so transport reuses the
//! connection adapter (`chat_completions.zig`) with a fixed definition while
//! the credential stays in fx's own `opencode_api_key` slot. The model list
//! comes from the server's `GET /v1/models` with the person's key, falling
//! back to the declared table when the list cannot be read.
const std = @import("std");
const catalog = @import("../core/gateway/model_catalog.zig");
const credentials = @import("../core/auth/credentials.zig");
const debug_trace = @import("../core/shared/debug_trace.zig");
const definitions = @import("../core/config/configured_provider.zig");
const gateway_provider = @import("../core/gateway/gateway_provider.zig");
const provider_catalog = @import("../core/auth/provider_catalog.zig");
const oauth_transport = @import("../core/auth/oauth_transport.zig");
const host = @import("../core/hosts/host.zig");
const provider_set = @import("../core/gateway/provider_set.zig");
const chat_completions = @import("chat_completions.zig");
const streams = @import("../core/agent/stream_provider.zig");
const transport = @import("configured_transport.zig");

const Allocator = std.mem.Allocator;

/// A model the Go table names that changes rarely enough to title sessions.
pub const title_model = "glm-5.3-flash";
/// The model fx selects before the server's list names one.
pub const default_model = "glm-5.3-flash";

/// The fixed transport definition. `auth.bearer` names the environment
/// variable hosts without fx's credential store read; requests built here
/// carry the resolved `opencode_api_key` credential instead.
const go_definition = definitions.Definition{
    .id = "opencode",
    .protocol = .@"openai-chat-completions",
    .base_url = "https://opencode.ai/inference/go/v1",
    .auth = .{ .bearer = "OPENCODE_API_KEY" },
    .title_model = title_model,
    .model_metadata = &.{
        .{ .id = default_model },
        .{ .id = "minimax-m3.1-flash" },
        .{ .id = "kimi-k3" },
    },
};

const base_bundle = chat_completions.bundle(&go_definition);

pub const provider_bundle = provider_set.Bundle{
    .presentation = provider_catalog.find(.opencode),
    .title_model = title_model,
    .agent_stream = base_bundle.agent_stream,
    .model_catalog = .{
        .context = null,
        .fetch_fn = fetchCatalog,
        .lookup_capabilities_fn = lookupCapabilities,
        .provider_id = .opencode,
    },
    .cli_model_catalog = .{ .context = null, .fetch_fn = fetchCliCatalog },
    .permission_reviewer = base_bundle.permission_reviewer,
};

fn lookupCapabilities(_: ?*anyopaque, _: []const u8) @import("../core/config/model_capabilities.zig").Capabilities {
    // The server's list carries no capability fields; fx probes nothing and
    // leaves every capability unknown.
    return .{};
}

/// The live list, or the declared table when the request fails. Caller frees
/// with `catalog.freeModelCatalog`.
fn fetchCatalog(_: ?*anyopaque, alloc: Allocator, input: catalog.FetchInput) Allocator.Error!catalog.ProviderResult {
    if (input.cancel_flag) |flag| if (flag.load(.seq_cst)) return .{ .failure = .{ .category = .cancellation } };
    const entries = try loadModels(alloc, input.cancel_flag);
    return .{ .catalog = entries.entries };
}

const LoadedModels = struct {
    entries: std.ArrayList(catalog.ModelCatalogEntry),
};

fn loadModels(alloc: Allocator, cancel_flag: ?*std.atomic.Value(bool)) Allocator.Error!LoadedModels {
    var entries: std.ArrayList(catalog.ModelCatalogEntry) = .empty;
    errdefer catalog.freeModelCatalog(alloc, &entries);

    // A key-only source never refreshes, so the transport is never used.
    const credential: ?credentials.Credential = blk: {
        const loaded = credentials.loadSource(
            alloc,
            oauth_transport.unavailable_provider,
            host.unavailable_secret_store,
            .opencode_api_key,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            break :blk null;
        };
        break :blk loaded;
    };
    var served = false;
    if (credential) |held| {
        var owned = held;
        defer owned.deinit(alloc);
        var result = transport.fetchModelIdsWithToken(alloc, &go_definition, cancel_flag, owned.token) catch |err| return err;
        defer if (result == .ids) transport.freeIds(alloc, &result.ids);
        switch (result) {
            .failure => |failure| debug_trace.logf("gateway", "event=opencode_models_unavailable reason={t}", .{failure}),
            .ids => |*ids| {
                served = true;
                for (ids.items) |id| try appendEntry(alloc, &entries, id);
            },
        }
    }
    // The declared table stands in when the server's list cannot be read
    // (`tests/tla/configured_provider/ConfiguredCatalog.tla` FallbackIsDeclared),
    // so signing in and switching never wait on a reachable Go endpoint.
    if (!served) {
        for (go_definition.model_metadata) |declared| try appendEntry(alloc, &entries, declared.id);
    }
    return .{ .entries = entries };
}

fn appendEntry(alloc: Allocator, entries: *std.ArrayList(catalog.ModelCatalogEntry), id: []const u8) Allocator.Error!void {
    const owned_id = try alloc.dupe(u8, id);
    errdefer alloc.free(owned_id);
    const owned_type = try alloc.dupe(u8, "language");
    errdefer alloc.free(owned_type);
    try entries.append(alloc, .{
        .id = owned_id,
        .model_type = owned_type,
        .has_tool_use = true,
        .has_reasoning = false,
        .has_vision = false,
        .has_file_input = false,
        .context_window = 0,
        .max_tokens = 0,
    });
}

fn fetchCliCatalog(_: ?*anyopaque, alloc: Allocator, input: gateway_provider.CliModelCatalogInput) gateway_provider.CliModelCatalogResult {
    const provenance = catalog.Provenance{ .access = catalog.AccessMetadata.init(input.access) };
    const exhausted: gateway_provider.CliModelCatalogResult = .{ .failure = .{ .access = provenance.access, .anonymous_fallback_used = false, .failure = .{ .category = .resource_exhausted } } };
    if (input.cancel_flag) |flag| if (flag.load(.seq_cst)) return .{ .failure = .{ .access = provenance.access, .anonymous_fallback_used = false, .failure = .{ .category = .cancellation } } };
    var loaded = loadModels(alloc, input.cancel_flag) catch return exhausted;
    defer catalog.freeModelCatalog(alloc, &loaded.entries);
    const ids = catalog.projectModelIds(alloc, loaded.entries.items) catch return exhausted;
    return .{ .loaded = .{ .ids = ids, .provenance = provenance, .notice = null } };
}

test "go definition keeps fx-owned request fields and names the env bearer" {
    try std.testing.expectEqualStrings("https://opencode.ai/inference/go/v1", go_definition.base_url);
    try std.testing.expectEqualStrings("OPENCODE_API_KEY", go_definition.auth.bearer);
    const url = try go_definition.request_url(std.testing.allocator);
    defer std.testing.allocator.free(url);
    try std.testing.expectEqualStrings("https://opencode.ai/inference/go/v1/chat/completions", url);
    const url_models = try go_definition.models_url(std.testing.allocator);
    defer std.testing.allocator.free(url_models);
    try std.testing.expectEqualStrings("https://opencode.ai/inference/go/v1/models", url_models);
}

test "the go transport builds a chat completions body bound to the opencode provider" {
    const alloc = std.testing.allocator;
    const request: streams.RequestData = .{
        .model = "glm-5.3-flash",
        .instructions = &.{.{ .role = .system, .content = "instructions" }},
        .messages = &.{.{ .role = .user, .content = "hello" }},
        .tool_choice = .auto,
        .provider_options = .{},
    };
    const body = try chat_completions.build_for(&go_definition, alloc, request);
    defer alloc.free(body);
    try std.testing.expect(std.mem.find(u8, body, "\"model\":\"glm-5.3-flash\"") != null);
    try std.testing.expect(std.mem.find(u8, body, "\"messages\"") != null);
}
