<#
.SYNOPSIS
    Compile Phase 7e HLSL compute kernels in crates/victory-gpu/kernels/ to DXIL (cs_6_0) via DXC.
#>
$ErrorActionPreference = 'Stop'

$dxc = (Get-Command dxc.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
if (-not $dxc) {
    $dxc = (Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\dxc.exe" -ErrorAction SilentlyContinue | Select-Object -Last 1 -ExpandProperty FullName)
}
if (-not $dxc) {
    throw "dxc.exe not found in PATH or Windows 10/11 SDK."
}

Write-Host "Using DXC: $dxc"
$kernels = Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.hlsl'
foreach ($k in $kernels) {
    $out = [IO.Path]::ChangeExtension($k.FullName, '.dxil')
    Write-Host "Compiling $($k.Name) -> $([IO.Path]::GetFileName($out))"
    & $dxc -T cs_6_0 -E main -O3 -WX -Fo $out $k.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "DXC failed on $($k.Name) with exit code $LASTEXITCODE"
    }
}
Write-Host "Compiled $($kernels.Count) kernels to DXIL."
