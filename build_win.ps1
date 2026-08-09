# Build/flash helper for Windows: the xtensa toolchain cannot read files under
# a non-ASCII path, so sync the project to an ASCII staging dir and run idf.py
# there. On an ASCII path you can just use idf.py directly.
#
#   .\build_win.ps1 [-Stage <dir>] [-Port COM12] [-Flash] [-FlashModel] [-Model <model.bin>] [-Monitor]
param(
    [string]$Stage = "$env:LOCALAPPDATA\esp32_idf_anekdot",
    [string]$Port = "COM12",
    [string]$Model = "$PSScriptRoot\..\model\export\model.bin",
    [string]$IdfProfile = "C:\Espressif\tools\Microsoft.v6.0.1.PowerShell_profile.ps1",
    [switch]$Flash,
    [switch]$FlashModel,
    [switch]$Monitor
)
$ErrorActionPreference = "Stop"
$src = $PSScriptRoot

New-Item -ItemType Directory -Force "$Stage\main\generated" | Out-Null
Copy-Item "$src\CMakeLists.txt", "$src\partitions.csv", "$src\sdkconfig.defaults" $Stage -Force
Copy-Item "$src\main\CMakeLists.txt", "$src\main\idf_component.yml", `
          "$src\main\main.c", "$src\main\web.c", "$src\main\app.h", `
          "$src\main\s3_matvec.c", "$src\main\s3_matvec.h" "$Stage\main" -Force
Copy-Item "$src\main\generated\vocab.h", "$src\main\generated\tokenizer_encoder.h" "$Stage\main\generated" -Force
Copy-Item "$src\runtime\llm.h", "$src\runtime\bpe_tokenizer.h" "$Stage\main" -Force

. $IdfProfile
Set-Location $Stage
idf.py build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Flash)      { idf.py -p $Port flash }
if ($FlashModel) { esptool.py -p $Port -b 921600 write_flash 0x1B0000 (Resolve-Path $Model) }
if ($Monitor)    { idf.py -p $Port monitor }
