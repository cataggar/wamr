//! Link-only consumer of the real static archive; not an application entry.
extern fn zamr_aot_contract_version() u32;

export fn zamr_native_archive_pie_entry() u32 {
    return zamr_aot_contract_version();
}
