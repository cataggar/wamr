#include "zamr_aot.h"

_Static_assert(sizeof(zamr_aot_value) == 16, "value ABI");
_Static_assert(offsetof(zamr_aot_value, bits) == 8, "value bits ABI");
_Static_assert(sizeof(zamr_aot_result) == 24, "result ABI");
_Static_assert(offsetof(zamr_aot_result, error_name) == 16, "error name ABI");
_Static_assert(sizeof(zamr_aot_config) == 72, "platform configuration ABI");
_Static_assert(sizeof(zamr_aot_import) == 80, "import ABI");
_Static_assert(sizeof(zamr_aot_load_timings) == 24, "timing ABI");

zamr_aot_result header_call(zamr_aot_handle *instance)
{
    const zamr_aot_value args[] = {
        { ZAMR_AOT_I32, 0, 20 }, { ZAMR_AOT_I32, 0, 22 }
    };
    zamr_aot_value result;
    return zamr_aot_call(instance, (const uint8_t *)"add", 3,
                         args, 2, &result, 1);
}

zamr_aot_result header_noop(zamr_aot_handle *instance)
{
    return zamr_aot_call(instance, (const uint8_t *)"_start", 6,
                         NULL, 0, NULL, 0);
}
