# Copy finished cluster outputs back into data/ (never overwrites a local file that already exists).
#   pwsh -NoLogo -NoProfile -File code/fetch_results.ps1 [-What table4|table2|all]
param([string]$What = 'all')
$ErrorActionPreference = 'Continue'
$L = Split-Path -Parent $PSScriptRoot
$SL = 'login-student-lab.mbzu.ae'; $SLR = '/home/jianxu.chen/cbio7401_sigma_repro'
$RTX = 'mbzuai-imran'; $RTXR = '/mnt/hdd2/Jianxu/projects/cbio7401_sigma_repro'

function Fetch-Files($hostName, $remoteDir, $localDir, [string[]]$names) {
    New-Item -ItemType Directory -Force $localDir | Out-Null
    foreach ($n in $names) {
        if (Test-Path (Join-Path $localDir $n)) { continue }
        scp -q -o BatchMode=yes -o ConnectTimeout=15 "${hostName}:$remoteDir/$n" "$localDir\" 2>$null
        if ($LASTEXITCODE -eq 0) { "fetched $remoteDir/$n" }
    }
}

if ($What -in 'table4', 'all') {
    # DECI / GraN-DAG baselines run on student-lab
    $dirs = ssh -o BatchMode=yes -o ConnectTimeout=15 $SL "cd $SLR/data/table4 && ls -d */baselines/*/ 2>/dev/null"
    foreach ($p in $dirs) {
        $p = $p.TrimEnd('/'); $parts = $p -split '/'
        Fetch-Files $SL "$SLR/data/table4/$p" (Join-Path $L "data\table4\$($parts[0])\baselines\$($parts[2])") @('result.json', 'pred_adj.csv', 'run.log')
    }
}
if ($What -in 'table2', 'all') {
    foreach ($src in @(@($SL, $SLR), @($RTX, $RTXR))) {
        $h = $src[0]; $root = $src[1]
        # only finished runs: sigma_discovery_eval.json is written last, after step 1, step 2 and the read-outs
        $names = ssh -o BatchMode=yes -o ConnectTimeout=15 $h "cd $root/data/table2 2>/dev/null && for d in T2-*; do [ -f `$d/sigma_discovery_eval.json ] && echo `$d; done"
        foreach ($n in $names) {
            $d = Join-Path $L "data\table2\$n"
            Fetch-Files $h "$root/data/table2/$n" (Join-Path $d 'cluster_logs') @('eval.log', 'step1.log', 'step2.log', 'STEP1_FALLBACK_USED', 'step1_archived_nan.log')
            Fetch-Files $h "$root/data/table2/$n/step2_structure_results" (Join-Path $d 'step2_structure_results') @((Get-Content (Join-Path $d 'repro_dataset.json') | ConvertFrom-Json).dataset_id + '_adj_weighted.csv')
            Fetch-Files $h "$root/data/table2/$n" $d @('sigma_discovery_eval.json')
            if (Test-Path (Join-Path $d 'cluster_logs\STEP1_FALLBACK_USED')) {
                if (-not (Test-Path (Join-Path $d 'STEP1_FALLBACK_USED'))) { Copy-Item (Join-Path $d 'cluster_logs\STEP1_FALLBACK_USED') $d }
            }
        }
    }
}
