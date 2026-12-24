//! Where compiled code finds a global. The compiler and the runtime have to agree on it.

/// The place of a global, relative to `VmCtx.globals_ptr`.
pub const GlobalSlot = packed struct(u32) {
    kind: Kind = .private,
    reserved: u1 = 0,
    words: u29 = 0,

    pub const Kind = enum(u2) {
        /// Only this instance can change the global.
        private,
        /// A number that this instance exports. Its `GlobalInstance` is here, so that
        /// other instances find the value, and this one needs no address for it.
        exported,
        /// A global of another instance, or an exported reference. The slot has the
        /// address of the value.
        address,
    };

    pub fn offset(self: GlobalSlot) u32 {
        return @as(u32, self.words) * 8;
    }

    /// The slot of a global that no other instance can change.
    pub fn private(byte_offset: u32) GlobalSlot {
        return .{ .words = @intCast(@divExact(byte_offset, 8)) };
    }
};

/// The space for the `GlobalInstance` of an exported number, in slots of 8 bytes. The
/// compiler does not know its layout, only that the value is at the start.
pub const instance_words = 32;
