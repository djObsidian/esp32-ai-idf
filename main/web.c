// SoftAP + HTTP UI: join the open AP "anekdoty", open http://192.168.4.1/.
// POST /gen streams generated token bytes as a chunked text/plain response,
// so the page renders tokens as they come off the model.
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "esp_http_server.h"

#include "app.h"

#define AP_SSID "anekdoty"
#define PROMPT_MAX 384

static const char PAGE[] =
"<!doctype html><html lang=ru><head><meta charset=utf-8>"
"<meta name=viewport content=\"width=device-width,initial-scale=1\">"
"<title>Анекдоты · ESP32-S3</title><style>"
"body{font:16px/1.5 system-ui,sans-serif;background:#14161a;color:#e8e6e3;"
"max-width:640px;margin:0 auto;padding:1.2em}"
"h1{font-size:1.25em}textarea{width:100%;box-sizing:border-box;height:4.5em;"
"background:#1d2026;color:inherit;border:1px solid #3a3f47;border-radius:8px;"
"padding:.6em;font:inherit}"
"button{background:#3b82f6;color:#fff;border:0;border-radius:8px;"
"padding:.55em 1.4em;font:inherit;cursor:pointer;margin-top:.6em}"
"button:disabled{opacity:.5}"
"pre{white-space:pre-wrap;word-wrap:break-word;background:#1d2026;"
"border-radius:8px;padding:.8em;min-height:6em;font:inherit}"
"#st{color:#9aa3ad;font-size:.85em}"
"label{color:#9aa3ad;font-size:.9em;display:block;margin-top:.5em}"
"input[type=range]{vertical-align:middle;width:11em}"
"</style></head><body>"
"<h1>Анекдоты на ESP32-S3</h1>"
"<textarea id=p placeholder=\"Начало анекдота (можно оставить пустым)\"></textarea>"
"<label>температура <span id=tv>0.85</span> "
"<input id=t type=range min=0.1 max=1.5 step=0.05 value=0.85></label>"
"<button id=go>Рассказать</button>"
"<pre id=out></pre><div id=st></div>"
"<script>"
"const $=id=>document.getElementById(id);"
"$('t').oninput=()=>$('tv').textContent=$('t').value;"
"$('go').onclick=async()=>{const b=$('go');b.disabled=true;"
"$('out').textContent=$('p').value;$('st').textContent='думаю...';"
"try{const r=await fetch('/gen?temp='+$('t').value,{method:'POST',body:$('p').value});"
"const rd=r.body.getReader();const dec=new TextDecoder();let txt='';"
"for(;;){const{done,value}=await rd.read();if(done)break;txt+=dec.decode(value,{stream:true});"
"const i=txt.lastIndexOf('\\u0000');"
"if(i>=0){$('st').textContent=txt.slice(i+1);txt=txt.slice(0,i);}"
"$('out').textContent=$('p').value+txt;}"
"}catch(e){$('st').textContent='ошибка: '+e;}"
"b.disabled=false;};"
"</script></body></html>";

static esp_err_t root_get(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  return httpd_resp_send(req, PAGE, HTTPD_RESP_USE_STRLEN);
}

static void chunk_sink(const uint8_t *bytes, int len, void *ctx) {
  httpd_resp_send_chunk((httpd_req_t *)ctx, (const char *)bytes, len);
}

static esp_err_t gen_post(httpd_req_t *req) {
  char prompt[PROMPT_MAX + 1] = {0};
  int total = 0;
  int want = req->content_len < PROMPT_MAX ? (int)req->content_len : PROMPT_MAX;
  while (total < want) {
    int r = httpd_req_recv(req, prompt + total, want - total);
    if (r <= 0) return ESP_FAIL;
    total += r;
  }
  prompt[total] = 0;

  float temp = 0.85f;
  char query[64], val[16];
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
      httpd_query_key_value(query, "temp", val, sizeof(val)) == ESP_OK)
    temp = strtof(val, NULL);

  httpd_resp_set_type(req, "text/plain; charset=utf-8");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  char stats[96] = "";
  if (generate_for_web(prompt, temp, 0, chunk_sink, req, stats, sizeof(stats))) {
    httpd_resp_send_chunk(req, "\xd0\xb7\xd0\xb0\xd0\xbd\xd1\x8f\xd1\x82\xd0\xbe...", -1);
    return httpd_resp_send_chunk(req, NULL, 0);
  }
  // NUL separator, then the stats line: the page splits on it.
  httpd_resp_send_chunk(req, "\0", 1);
  httpd_resp_send_chunk(req, stats, -1);
  return httpd_resp_send_chunk(req, NULL, 0);
}

void web_start(void) {
  esp_err_t err = nvs_flash_init();
  if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    nvs_flash_erase();
    nvs_flash_init();
  }
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_ap();

  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));
  wifi_config_t ap = {0};
  strcpy((char *)ap.ap.ssid, AP_SSID);
  ap.ap.ssid_len = strlen(AP_SSID);
  ap.ap.channel = 1;
  ap.ap.max_connection = 4;
  ap.ap.authmode = WIFI_AUTH_OPEN;
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
  ESP_ERROR_CHECK(esp_wifi_start());

  httpd_config_t hc = HTTPD_DEFAULT_CONFIG();
  hc.stack_size = 16384;
  hc.core_id = 0;  // keep the SIMD worker alone on core 1
  hc.lru_purge_enable = true;
  httpd_handle_t server = NULL;
  ESP_ERROR_CHECK(httpd_start(&server, &hc));
  static const httpd_uri_t u_root = {.uri = "/", .method = HTTP_GET, .handler = root_get};
  static const httpd_uri_t u_gen = {.uri = "/gen", .method = HTTP_POST, .handler = gen_post};
  httpd_register_uri_handler(server, &u_root);
  httpd_register_uri_handler(server, &u_gen);

  printf("web: AP \"%s\" (open) -> http://192.168.4.1/\n", AP_SSID);
}
