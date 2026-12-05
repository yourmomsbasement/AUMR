<#
.SYNOPSIS
    Phase 0 memory and frame-time measurement harness for VIctory-nvidia.

.DESCRIPTION
    Runs a fixed scene N times under optional Windows Job Object commit limits
    and environment switches, sampling process memory (private bytes, working set,
    peak working set) every second and parsing VIctory's runtime log for
    frame-time percentiles (p50/p95/p99), preparation-thread ms, VRAM usage/budget,
    and CPU->GPU / GPU->CPU transfer rates.

    Writes results to D:\victory-data\measurements\<date>-<scene>.json (or -OutDir).
    Checks repeatability across runs against the 5% noise bound from docs/findings.md.
#>
[CmdletBinding()]
param(
    [ValidateSet('opening-rooms', 'boat-ride', 'street-chase', 'custom')]
    [string]$Scene = 'opening-rooms',

    [ValidateRange(1, 50)]
    [int]$Runs = 2,

    [ValidateRange(10, 86400)]
    [int]$Seconds = 420,

    [string]$Runtime = (Join-Path (Split-Path $PSScriptRoot) 'target\diag\victory.exe'),

    [string]$TitleExe = '',

    [string]$ConfigPath = '',

    [ValidateSet('series-x', 'series-s')]
    [string]$Console = 'series-x',

    [double]$CommitCapGB = 0,

    [string]$OutDir = 'D:\victory-data\measurements',

    [string]$Label = '',

    [hashtable]$EnvVars = @{},

    [string[]]$SceneKeys = @(),

    [switch]$NoPlayPreset,

    [switch]$MemoryMap
)

$ErrorActionPreference = 'Stop'

# Optional Job Object helper for constrained-memory testing (16 GB / 24 GB caps).
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class VictoryJobObject {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern IntPtr CreateJobObjectW(IntPtr lpJobAttributes, string lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool SetInformationJobObject(IntPtr hJob, int infoClass, IntPtr lpInfo, uint cbInfo);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool CloseHandle(IntPtr hObject);

    [StructLayout(LayoutKind.Sequential)]
    public struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct IO_COUNTERS {
        public ulong ReadOperationCount;
        public ulong WriteOperationCount;
        public ulong OtherOperationCount;
        public ulong ReadTransferCount;
        public ulong WriteTransferCount;
        public ulong OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }

    public const int JobObjectExtendedLimitInformation = 9;
    public const uint JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200;
    public const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;

    public static IntPtr CreateWithCommitLimit(ulong limitBytes) {
        IntPtr job = CreateJobObjectW(IntPtr.Zero, null);
        if (job == IntPtr.Zero) return IntPtr.Zero;
        var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        info.JobMemoryLimit = new UIntPtr(limitBytes);
        int size = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
        IntPtr ptr = Marshal.AllocHGlobal(size);
        try {
            Marshal.StructureToPtr(info, ptr, false);
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, ptr, (uint)size)) {
                CloseHandle(job);
                return IntPtr.Zero;
            }
        } finally {
            Marshal.FreeHGlobal(ptr);
        }
        return job;
    }
}
"@

function Get-Percentile([double[]]$Values, [double]$Pct) {
    if (-not $Values -or $Values.Count -eq 0) { return $null }
    $sorted = $Values | Sort-Object
    $idx = [Math]::Floor(($Pct / 100.0) * ($sorted.Count - 1))
    $idx = [Math]::Max(0, [Math]::Min($sorted.Count - 1, $idx))
    return [Math]::Round($sorted[$idx], 3)
}

function Get-SpreadSummary([double[]]$Values) {
    $valid = @($Values | Where-Object { $null -ne $_ })
    if ($valid.Count -eq 0) { return $null }
    $sorted = $valid | Sort-Object
    $median = Get-Percentile $sorted 50
    $min = [Math]::Round($sorted[0], 3)
    $max = [Math]::Round($sorted[$sorted.Count - 1], 3)
    $spreadPct = if ($median -gt 0) { [Math]::Round((($max - $min) / $median) * 100.0, 2) } else { 0.0 }
    return [ordered]@{
        median = $median
        min = $min
        max = $max
        spread_pct = $spreadPct
        within_5pct_noise = ($spreadPct -le 5.0)
    }
}

function Resolve-TitleAndConfig {
    if ($TitleExe -and (Test-Path -LiteralPath $TitleExe)) {
        return @{ Title = $TitleExe; Config = $ConfigPath }
    }
    $launcher = 'D:\Leonida\Start-Victory.ps1'
    if (Test-Path -LiteralPath $launcher) {
        $settings = & $launcher -Mode Config -Runtime $Runtime
        $cfgLine = $settings | Select-String '^config file\s*:\s*(.+)$'
        $dirLine = $settings | Select-String '^game_dir\s*:\s*(.+)$'
        if ($cfgLine -and $dirLine) {
            $cfg = $cfgLine.Matches[0].Groups[1].Value.Trim()
            $pkg = $dirLine.Matches[0].Groups[1].Value.Trim()
            $manifest = [xml](Get-Content -LiteralPath (Join-Path $pkg 'MicrosoftGame.config') -Raw)
            $exe = (Get-Item -LiteralPath (Join-Path $pkg $manifest.Game.ExecutableList.Executable.Name)).FullName
            return @{ Title = $exe; Config = $cfg }
        }
    }
    throw "Could not resolve title executable. Pass -TitleExe (and optionally -ConfigPath)."
}

function Parse-VictoryLog([string]$LogPath) {
    $frameMs = New-Object System.Collections.Generic.List[double]
    $prepMs = New-Object System.Collections.Generic.List[double]
    $cpuToGpuMb = New-Object System.Collections.Generic.List[double]
    $gpuToCpuMb = New-Object System.Collections.Generic.List[double]
    $vramUsedGb = New-Object System.Collections.Generic.List[double]
    $vramBudgetGb = New-Object System.Collections.Generic.List[double]
    $deviceLost = $false
    $commitLimitHit = $false

    if (-not (Test-Path -LiteralPath $LogPath)) {
        return [ordered]@{ device_lost = $false; commit_limit_hit = $false }
    }

    foreach ($raw in [System.IO.File]::ReadLines($LogPath)) {
        $line = [regex]::Replace($raw, '\x1b\[[0-9;]*[A-Za-z]', '')
        if ($line -match 'DXGI_ERROR_DEVICE_REMOVED|DXGI_ERROR_DEVICE_RESET|device removed|device lost') {
            $deviceLost = $true
        }
        if ($line -match 'ERROR_COMMITMENT_LIMIT|E_OUTOFMEMORY') {
            $commitLimitHit = $true
        }
        if ($line -match '[0-9.]+\s+fps,\s+([0-9.]+)\s+ms/frame\s+\(([0-9.]+)\s+preparing:\s+copies\s+[0-9.]+\s+ms\s+([0-9.]+)\s+MB,.*?copying back\s+([0-9.]+)\s+MB') {
            $frameMs.Add([double]$Matches[1])
            $prepMs.Add([double]$Matches[2])
            $cpuToGpuMb.Add([double]$Matches[3])
            $gpuToCpuMb.Add([double]$Matches[4])
        } elseif ($line -match '[0-9.]+\s+fps,\s+([0-9.]+)\s+ms/frame') {
            $frameMs.Add([double]$Matches[1])
        }
        if ($line -match "the card's own:\s+budget\s+([0-9.]+)\s+MB,\s+in use\s+([0-9.]+)\s+MB") {
            $vramBudgetGb.Add([Math]::Round(([double]$Matches[1]) / 1024.0, 3))
            $vramUsedGb.Add([Math]::Round(([double]$Matches[2]) / 1024.0, 3))
        } elseif ($line -match 'vram=([0-9.]+)/([0-9.]+)\s*GB' -or $line -match 'VRAM\s+([0-9.]+)/([0-9.]+)\s+GB') {
            $vramUsedGb.Add([double]$Matches[1])
            $vramBudgetGb.Add([double]$Matches[2])
        }
    }

    return [ordered]@{
        frame_samples = $frameMs.Count
        frame_ms_p50 = Get-Percentile $frameMs.ToArray() 50
        frame_ms_p95 = Get-Percentile $frameMs.ToArray() 95
        frame_ms_p99 = Get-Percentile $frameMs.ToArray() 99
        prep_ms_p50 = Get-Percentile $prepMs.ToArray() 50
        prep_ms_p95 = Get-Percentile $prepMs.ToArray() 95
        cpu_to_gpu_mb_per_frame_p50 = Get-Percentile $cpuToGpuMb.ToArray() 50
        gpu_to_cpu_mb_per_frame_p50 = Get-Percentile $gpuToCpuMb.ToArray() 50
        vram_used_gb_peak = if ($vramUsedGb.Count -gt 0) { [Math]::Round(($vramUsedGb | Measure-Object -Maximum).Maximum, 3) } else { $null }
        vram_budget_gb = if ($vramBudgetGb.Count -gt 0) { [Math]::Round($vramBudgetGb[0], 3) } else { $null }
        device_lost = $deviceLost
        commit_limit_hit = $commitLimitHit
    }
}

if (-not (Test-Path -LiteralPath $Runtime)) {
    throw "Runtime executable not found: $Runtime (build with: cargo build --profile diag -p victory --features diagnostics)"
}

$resolved = Resolve-TitleAndConfig
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$dateStamp = Get-Date -Format 'yyyy-MM-dd'
$suffix = if ($Label) { "-$Label" } else { '' }
$outFile = Join-Path $OutDir "$dateStamp-$Scene$suffix.json"

$runResults = New-Object System.Collections.Generic.List[object]

for ($r = 1; $r -le $Runs; $r++) {
    $runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $runDir = Join-Path $OutDir "runs\$dateStamp-$Scene$suffix-run$r-$runStamp"
    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    $stdoutPath = Join-Path $runDir 'stdout.txt'
    $logPath = Join-Path $runDir 'runtime.log'
    $tracePath = Join-Path $runDir 'memory-trace.json'

    $psi = [Diagnostics.ProcessStartInfo]::new($Runtime)
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.Arguments = "run `"$($resolved.Title)`" --execute --console $Console"
    if ($resolved.Config) {
        $psi.WorkingDirectory = Split-Path $resolved.Config
        $psi.EnvironmentVariables['VICTORY_CONFIG'] = $resolved.Config
    }
    $psi.EnvironmentVariables['VICTORY_LOG'] = 'info'
    $psi.EnvironmentVariables['VICTORY_MEMORY_MAP'] = if ($MemoryMap) { '1' } else { '0' }
    $psi.EnvironmentVariables['VICTORY_MEMORY_TRACE'] = $tracePath
    if (-not $NoPlayPreset) {
        # Mirror apps/victory/src/play.rs SETTINGS so measurements run at the real play config.
        $playPreset = @{
            VICTORY_THIN = '1'
            VICTORY_ASYNC_QUEUE = '1'
            VICTORY_JOIN_PARTS = '8'
            VICTORY_RELAY = '2'
            VICTORY_RELAY_COPY = '1'
            VICTORY_WIDE_BACK = '1'
            VICTORY_CARD_REHASH_RUNS = '1'
            VICTORY_JOIN_COPIES = '1'
            VICTORY_CARD_STEPS = '2'
            VICTORY_CARD_AWAKE = '1'
            VICTORY_CARD_POOL = '1'
            VICTORY_POOL_CARD_HASHES = '1'
            VICTORY_CARD_BUFFERS_MIN_KB = '64'
            VICTORY_INDIRECT_WINDOW = '1'
            VICTORY_INDIRECT_BATCH = '2'
            VICTORY_UPLOAD_AHEAD = '1'
            VICTORY_SHOW_AFTER = '1'
            VICTORY_MAP_THREADS = '1'
            VICTORY_WC_NO_BACK = '1'
            VICTORY_WC_NO_BACK_MIN_KB = '1024'
            VICTORY_SOFT_VIEWS = 'copies'
            VICTORY_GUARD_HOT = '100'
            VICTORY_TEXTURE_POOL = '1'
            VICTORY_RIPE_BLOCKS = '0'
            VICTORY_TEXTURE_NO_WAIT = '1'
            VICTORY_TEXTURE_CATCHUP = '0'
            VICTORY_TEXTURE_STAGE_MS = '16'
            VICTORY_LEVELS_ON_DEMAND = '0'
            VICTORY_PRELUDE_UPLOADS = '1'
            VICTORY_SHOW_NEW_LATER = '1'
            VICTORY_POOL_SMALL = '1'
            VICTORY_TABLED_REREAD = '1'
            VICTORY_QUEUE_HOST_TEXTURES = '0'
            VICTORY_HEAP_SYNC_FIRST = '1'
            VICTORY_SYNC_IN_PLACE = '1'
            VICTORY_SPANS_QUICK = '1'
            VICTORY_SYNC_FINE = '1'
            VICTORY_HEAP_SYNC_AT_SUBMIT = '1'
            VICTORY_AMBIENT = '0.8'
            VICTORY_AMBIENT_AIR = '1.5'
            VICTORY_AMBIENT_SPECULAR = '1'
            VICTORY_EARLY_DEPTH = '1'
            VICTORY_LEAVE_OUT = '02384a60fda6f2d0,731a39171b568298'
            VICTORY_PIPELINE_BOOK = '1'
        }
        foreach ($pk in $playPreset.Keys) {
            $psi.EnvironmentVariables[$pk] = $playPreset[$pk]
        }
    }
    $effectiveKeys = $SceneKeys
    if ($effectiveKeys.Count -eq 0 -and $Scene -eq 'opening-rooms') {
        $effectiveKeys = @(50..86 | Where-Object { ($_ - 50) % 4 -eq 0 } | ForEach-Object { "${_}:Enter" })
        $effectiveKeys += '92:Down','94:Enter','114:Down','116:Down','118:Enter','140:Enter','143:Down','145:Enter','148:Down','150:Enter','156:Up','157:Up','159:Enter','162:Down','163:Down','165:Enter'
        $effectiveKeys += 172..245 | Where-Object { ($_ - 172) % 5 -eq 0 } | ForEach-Object { "${_}:Enter" }
        $effectiveKeys += '280:W','281:W','282:D','283:D','300:I','301:J'
    }
    if ($effectiveKeys.Count -gt 0) {
        $psi.EnvironmentVariables['VICTORY_KEYS'] = $effectiveKeys -join ','
    }
    foreach ($k in $EnvVars.Keys) {
        $psi.EnvironmentVariables[$k] = [string]$EnvVars[$k]
    }
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true

    $job = [IntPtr]::Zero
    if ($CommitCapGB -gt 0) {
        $capBytes = [uint64]([Math]::Floor($CommitCapGB * 1073741824.0))
        $job = [VictoryJobObject]::CreateWithCommitLimit($capBytes)
        if ($job -eq [IntPtr]::Zero) {
            throw "Failed to create Windows Job Object with commit limit ${CommitCapGB} GB."
        }
    }

    $outStream = [IO.File]::Open($stdoutPath, 'CreateNew', 'Write', 'Read')
    $errStream = [IO.File]::Open($logPath, 'CreateNew', 'Write', 'Read')
    $samples = New-Object System.Collections.Generic.List[object]
    $proc = $null
    $outTask = $null
    $errTask = $null

    try {
        Write-Host "[$Scene] Run $r/$Runs starting (seconds=$Seconds, commitCapGB=$CommitCapGB)..."
        $proc = [Diagnostics.Process]::Start($psi)
        if ($job -ne [IntPtr]::Zero) {
            $null = [VictoryJobObject]::AssignProcessToJobObject($job, $proc.Handle)
        }
        $outTask = $proc.StandardOutput.BaseStream.CopyToAsync($outStream)
        $errTask = $proc.StandardError.BaseStream.CopyToAsync($errStream)

        $sw = [Diagnostics.Stopwatch]::StartNew()
        while (-not $proc.HasExited -and $sw.Elapsed.TotalSeconds -lt $Seconds) {
            try {
                $proc.Refresh()
                $samples.Add([ordered]@{
                    t_s = [Math]::Round($sw.Elapsed.TotalSeconds, 1)
                    private_mb = [Math]::Round($proc.PrivateMemorySize64 / 1MB, 2)
                    commit_mb = [Math]::Round($proc.PagedMemorySize64 / 1MB, 2)
                    working_set_mb = [Math]::Round($proc.WorkingSet64 / 1MB, 2)
                    peak_working_set_mb = [Math]::Round($proc.PeakWorkingSet64 / 1MB, 2)
                })
            } catch {
                break
            }
            Start-Sleep -Milliseconds 1000
        }

        $timedOut = -not $proc.HasExited
        if ($timedOut) {
            if ($proc.CloseMainWindow()) { $null = $proc.WaitForExit(5000) }
            if (-not $proc.HasExited) { $proc.Kill(); $proc.WaitForExit() }
        }
        $exitCode = $proc.ExitCode
    } finally {
        if ($outTask -and $errTask) { [Threading.Tasks.Task]::WaitAll($outTask, $errTask) }
        $errStream.Dispose()
        $outStream.Dispose()
        if ($proc) { $proc.Dispose() }
        if ($job -ne [IntPtr]::Zero) { $null = [VictoryJobObject]::CloseHandle($job) }
    }

    $privVals = @($samples | ForEach-Object { [double]$_.private_mb })
    $wsVals = @($samples | ForEach-Object { [double]$_.working_set_mb })
    $peakWs = if ($samples.Count -gt 0) { ($samples | ForEach-Object { [double]$_.peak_working_set_mb } | Measure-Object -Maximum).Maximum } else { $null }
    $logStats = Parse-VictoryLog $logPath

    $runResults.Add([ordered]@{
        run = $r
        run_dir = $runDir
        trace_path = if (Test-Path -LiteralPath $tracePath) { $tracePath } else { $null }
        timed_out = $timedOut
        exit_code = $exitCode
        sample_count = $samples.Count
        private_mb_p50 = Get-Percentile $privVals 50
        private_mb_peak = if ($privVals.Count -gt 0) { [Math]::Round(($privVals | Measure-Object -Maximum).Maximum, 2) } else { $null }
        working_set_mb_p50 = Get-Percentile $wsVals 50
        peak_working_set_mb = $peakWs
        log = $logStats
        samples = $samples
    })
}

$summary = [ordered]@{
    date = $dateStamp
    scene = $Scene
    label = $Label
    console = $Console
    runtime = $Runtime
    commit_cap_gb = $CommitCapGB
    env_vars = $EnvVars
    runs_count = $Runs
    aggregate = [ordered]@{
        private_mb_peak = Get-SpreadSummary (@($runResults | ForEach-Object { $_.private_mb_peak }))
        working_set_mb_p50 = Get-SpreadSummary (@($runResults | ForEach-Object { $_.working_set_mb_p50 }))
        frame_ms_p50 = Get-SpreadSummary (@($runResults | ForEach-Object { $_.log.frame_ms_p50 }))
        frame_ms_p95 = Get-SpreadSummary (@($runResults | ForEach-Object { $_.log.frame_ms_p95 }))
        prep_ms_p50 = Get-SpreadSummary (@($runResults | ForEach-Object { $_.log.prep_ms_p50 }))
        device_losses = (@($runResults | Where-Object { $_.log.device_lost })).Count
        commit_limit_hits = (@($runResults | Where-Object { $_.log.commit_limit_hit })).Count
    }
    runs = $runResults
}

$summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $outFile -Encoding UTF8
Write-Host "Measurement written to $outFile"
