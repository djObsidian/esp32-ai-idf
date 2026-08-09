# llm.h comes from the repo's runtime/ when building in place; build_win.ps1
# copies the tree to an ASCII staging path (the Windows toolchain cannot read
# non-ASCII paths) and drops llm.h next to main.c instead.
set(LLM_RUNTIME "${CMAKE_CURRENT_SOURCE_DIR}/../runtime")
if(EXISTS "${LLM_RUNTIME}/llm.h")
    set(LLM_INCLUDE "${LLM_RUNTIME}")
else()
    set(LLM_INCLUDE ".")
endif()

idf_component_register(
    SRCS "main.c" "s3_matvec.c" "web.c"
    INCLUDE_DIRS "." "${LLM_INCLUDE}"
    PRIV_REQUIRES esp_partition esp_timer heap esp_wifi esp_netif esp_event
                  nvs_flash esp_http_server
)
