<#
.SYNOPSIS
    Builds Sun Dancer for Skyrim SE/AE (CBBE 3BA and UBE) and packages it in 2K, 4K and 8K, with optional PBR add-ons
    for PG Patcher.

.DESCRIPTION
    1. Reference data (UBE body, feet, hands, head, sliders, test presets, skeleton) from the Mod Organizer 2 mods
       folder -> -Work\ref (tools\extract_refs.py, only if missing).
    2. Meshes, BodySlide projects, ground models, first-person arms, the cloth physics (SMP system files) and the
       scythes (tools\build_meshes.py, Blender); the CBBE 3BA version converted from the UBE pieces
       (tools\build_3ba.py); the scythe enchantments' effect palettes (tools\make_fx.py).
    3. Texture atlases painted at 8192 px, reduced to 4096 and 2048 px, vanilla and PBR sets (tools\make_textures.py).
    4. Plugins "[Tinesh] Sun Dancer.esp" and "[Tinesh] Sun Dancer UBE patch.esp" (plugin\, Mutagen).
    5. Packages in -Packages (-Format zip, the default, or 7z):
         Sun Dancer - 3BA and UBE (<res>) - <version>.zip      FOMOD installer: CBBE 3BA core + optional UBE patch
         Sun Dancer - PBR for PG Patcher (<res>) - <version>.zip  PBR textures + PBRNifPatcher JSON only
       (with -NoCBBE3BA the main package is "Sun Dancer - UBE (<res>)", without an installer, as in 1.0.)
       The PBR add-on is installed on top of a main package; PG Patcher turns the meshes into TruePBR when it is run.
    With -Install the chosen resolution replaces the contents of the two Mod Organizer 2 mod folders (meta.ini is
    kept); Mod Organizer 2 must be closed.
    With -Public the BodySlide data carry only UBE's own sliders: the sliders of an add-on to the UBE slider sets
    (such as the Necoco add-on, when it is installed) are left out, since their data are not ours to redistribute.
    Release packages are always built with -Public.

.EXAMPLE
    .\build.ps1 -Public            # the release packages
    .\build.ps1 -Install           # a personal build (add-on sliders kept) installed into the Mod Organizer 2 folders
#>
param(
    [string] $Version = "1.1",
    [string] $Work = "$PSScriptRoot\cache",
    [string] $Out = "$PSScriptRoot\out",
    [string] $Packages = "$PSScriptRoot\dist",
    [string] $Game = "C:\Modding\TrueNorth\Stock Game\Data",
    [string] $Mods = "C:\Modding\TrueNorth\mods",
    [string] $ModFolder = "C:\Modding\TrueNorth\mods\[NoDelete] Tinesh - Sun Dancer (UBE)",
    [string] $PbrFolder = "C:\Modding\TrueNorth\mods\[NoDelete] Tinesh - Sun Dancer PBR (PG Patcher)",
    [string] $Blender = "C:\Modding\_tools\blender\blender-4.5.10-windows-x64\blender.exe",
    [string] $SevenZip = "C:\Modding\_tools\7z\7z.exe",
    [string] $Dotnet = "C:\Modding\_tools\dotnet\dotnet.exe",
    [ValidateSet("2K", "4K", "8K")] [string] $InstallResolution = "8K",
    [string[]] $Resolutions = @("2K", "4K", "8K"),
    [ValidateSet("zip", "7z")] [string] $Format = "zip",
    [switch] $SkipMeshes,
    [switch] $SkipTextures,
    [switch] $Install,
    [switch] $Public,
    # 1.1: also convert the pieces to CBBE 3BA (tools\build_3ba.py; needs UBE's conversion reference in
    # -Work\refs\ube_convref and the CBBE 3BA references, extracted on first use). Without it: UBE only (1.0 layout)
    [switch] $NoCBBE3BA
)
$ErrorActionPreference = "Continue"
$env:MK_MODS = $Mods
$env:MK_PUBLIC = $(if ($Public) { "1" } else { "" })
# the public packages are built from UBE's own slider sets (cache\ref_ube); a personal build uses the installed sets
# (add-ons included, cache\ref). 1.0 built both from the installed sets and left the add-on's sliders out, which also
# dropped three of UBE's own sliders whose data the add-on overrides (fixed in 1.1)
$refName = $(if ($Public) { "ref_ube" } else { "ref" })
$env:MK_REF = $refName
$env:DOTNET_ROOT = Split-Path $Dotnet
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$resolutions = $Resolutions
$data = Join-Path $Out "data"
$textureSets = Join-Path $Out "textures"
$report = Join-Path $Out "meshes_report.json"
$ube = Join-Path $Mods "[NoDelete] UBE 2.0 - Ultimate Body Enhancer\UBE_AllRace.esp"

foreach ($r in @("ref", $refName) | Select-Object -Unique) {
    if (-not (Test-Path (Join-Path $Work "$r\body.pkl"))) {
        $pure = $(if ($r -eq "ref_ube") { "--pure" } else { "" })
        & $Blender --background --factory-startup --python "$PSScriptRoot\tools\extract_refs.py" -- (Join-Path $Work $r) $pure |
            Select-String -Pattern "sliders|verts|presets|Error|Traceback"
        if (-not (Test-Path (Join-Path $Work "$r\body.pkl"))) { throw "Reference extraction failed" }
    }
}
$vanilla = Join-Path $Work "refs\vanilla"
$needed = @("meshes\armor\studded\male\body_go.nif", "meshes\weapons\steel\steelbattleaxe.nif",
    "meshes\weapons\steel\1stpersonsteelwaraxe.nif")
foreach ($bsa in @("Skyrim - Meshes0.bsa", "Skyrim - Meshes1.bsa")) {
    $missing = $needed | Where-Object { -not (Test-Path (Join-Path $vanilla $_)) }
    if ($missing) { python "$PSScriptRoot\tools\lib\bsa_get.py" "$Game\$bsa" $vanilla @missing | Out-Null }
}

if (-not $SkipMeshes) {
    foreach ($generated in @("meshes", "CalienteTools")) {
        $path = Join-Path $data $generated
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force }
    }
    if (Test-Path $report) { Remove-Item $report }
    $parts = Join-Path $Work "parts_ube.pkl"
    $env:MK_SAVE_PARTS = $(if ($NoCBBE3BA) { "" } else { $parts })
    & $Blender --background --factory-startup --python "$PSScriptRoot\tools\build_meshes.py" -- $Work $Out |
        Select-String -Pattern "public build|built|exported|first-person| vs |done|Error|Traceback"
    $env:MK_SAVE_PARTS = ""
    if (-not (Test-Path $report)) { throw "Mesh build failed" }
    if (-not $NoCBBE3BA) {
        if (-not (Test-Path (Join-Path $Work "ref_3ba\body.pkl"))) {
            & $Blender --background --factory-startup --python "$PSScriptRoot\tools\extract_refs.py" -- (Join-Path $Work "ref_3ba") --body 3ba |
                Select-String -Pattern "sliders|Error|Traceback"
        }
        & $Blender --background --factory-startup --python "$PSScriptRoot\tools\build_3ba.py" -- $Work $Out $parts |
            Select-String -Pattern "3BA|correspondence|converted| vs |done|Error|Traceback"
        if (-not (Select-String -Path $report -Pattern '"3ba"' -Quiet)) { throw "3BA conversion failed" }
        Remove-Item $parts
    }
}
# the enchantment's effect palettes (Eclipse Scythe): data\textures\Tinesh\SunDancer\fx
python "$PSScriptRoot\tools\make_fx.py" $Work $data $Game | Select-String -Pattern "fx palette|Error|Traceback"
if ($LASTEXITCODE) { throw "Effect palettes failed" }
if (-not $SkipTextures) {
    if (Test-Path -LiteralPath $textureSets) { Remove-Item -LiteralPath $textureSets -Recurse -Force }
    python "$PSScriptRoot\tools\make_textures.py" $Work $textureSets --sets ($resolutions -join ",") |
        Select-String -Pattern "compressed|Error|Traceback"
    if ($LASTEXITCODE) { throw "Texture build failed" }
}

& $Dotnet run -c Release --project "$PSScriptRoot\plugin" -- "$Game\Skyrim.esm" $ube $data $report $Version
if ($LASTEXITCODE) { throw "Plugin generation failed" }

New-Item -ItemType Directory -Force $Packages | Out-Null
$split = Select-String -Path $report -Pattern '"3ba"' -Quiet
$mainName = $(if ($split) { "3BA and UBE" } else { "UBE" })
foreach ($res in $resolutions) {
    $stage = Join-Path $Out "package\main\$res"
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    if ($split) {
        # FOMOD: "00 Core" (CBBE 3BA: base plugin, shared meshes, textures, BodySlide 3BA) always, "01 UBE" (the UBE
        # patch, the UBE meshes and BodySlide UBE) recommended when UBE_AllRace.esp is active
        $core = Join-Path $stage "00 Core"
        $ubeDir = Join-Path $stage "01 UBE"
        New-Item -ItemType Directory -Force (Join-Path $core "textures\Tinesh\SunDancer"), $ubeDir | Out-Null
        Copy-Item -LiteralPath (Join-Path $data "[Tinesh] Sun Dancer.esp") $core
        Copy-Item -LiteralPath (Join-Path $data "[Tinesh] Sun Dancer UBE patch.esp") $ubeDir
        Copy-Item -LiteralPath (Join-Path $data "meshes") $core -Recurse
        Remove-Item -LiteralPath (Join-Path $core "meshes\!UBE") -Recurse -Force
        New-Item -ItemType Directory -Force (Join-Path $ubeDir "meshes\!UBE") | Out-Null
        Copy-Item -LiteralPath (Join-Path $data "meshes\!UBE\Tinesh") (Join-Path $ubeDir "meshes\!UBE") -Recurse
        # (the ground models and the circlet are shared: in the core)
        Get-ChildItem -LiteralPath (Join-Path $ubeDir "meshes\!UBE\Tinesh\SunDancer") -File |
            Where-Object { $_.Name -like "*_gnd.nif" -or $_.Name -eq "circlet.nif" } | Remove-Item -Force
        Copy-Item -LiteralPath (Join-Path $data "textures") $core -Recurse -Force
        foreach ($pair in @(@($core, "Sun Dancer 3BA"), @($ubeDir, "Sun Dancer"))) {
            $bs = Join-Path $pair[0] "CalienteTools\BodySlide"
            New-Item -ItemType Directory -Force (Join-Path $bs "SliderSets"), (Join-Path $bs "SliderGroups"), (Join-Path $bs "ShapeData") | Out-Null
            Copy-Item -LiteralPath (Join-Path $data "CalienteTools\BodySlide\SliderSets\$($pair[1]).osp") (Join-Path $bs "SliderSets")
            Copy-Item -LiteralPath (Join-Path $data "CalienteTools\BodySlide\SliderGroups\$($pair[1]).xml") (Join-Path $bs "SliderGroups")
            Copy-Item -LiteralPath (Join-Path $data "CalienteTools\BodySlide\ShapeData\$($pair[1])") (Join-Path $bs "ShapeData") -Recurse
        }
        Copy-Item (Join-Path $textureSets "$res\vanilla\*.dds") (Join-Path $core "textures\Tinesh\SunDancer")
        Copy-Item -Recurse "$PSScriptRoot\fomod" $stage
    } else {
        New-Item -ItemType Directory -Force (Join-Path $stage "textures\Tinesh\SunDancer") | Out-Null
        Get-ChildItem -LiteralPath $data | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $stage -Recurse -Force }
        Copy-Item (Join-Path $textureSets "$res\vanilla\*.dds") (Join-Path $stage "textures\Tinesh\SunDancer")
    }
    $pbr = Join-Path $Out "package\pbr\$res"
    if (Test-Path -LiteralPath $pbr) { Remove-Item -LiteralPath $pbr -Recurse -Force }
    New-Item -ItemType Directory -Force (Join-Path $pbr "textures\pbr\Tinesh\SunDancer") | Out-Null
    Copy-Item -Recurse "$PSScriptRoot\pbr\PBRNifPatcher" $pbr
    Copy-Item (Join-Path $textureSets "$res\pbr\*.dds") (Join-Path $pbr "textures\pbr\Tinesh\SunDancer")
    foreach ($pkg in @(@($stage, "Sun Dancer - $mainName ($res) - $Version.$Format"),
                       @($pbr, "Sun Dancer - PBR for PG Patcher ($res) - $Version.$Format"))) {
        $archive = Join-Path $Packages $pkg[1]
        if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
        & $SevenZip a "-t$Format" -mx=9 $archive "$($pkg[0])\*" | Out-Null
        if ($LASTEXITCODE) { throw "Packaging failed: $($pkg[1])" }
        "{0}  {1:N1} MB" -f $archive, ((Get-Item -LiteralPath $archive).Length / 1MB)
    }
}

if ($Install) {
    if (Get-Process ModOrganizer -ErrorAction SilentlyContinue) { throw "Close Mod Organizer 2 before installing." }
    # (a FOMOD package installs as its two folders together: what the installer does with both options chosen)
    $main = Join-Path $Out "package\main\$InstallResolution"
    if ($split) {
        $merged = Join-Path $Out "package\installed\$InstallResolution"
        if (Test-Path -LiteralPath $merged) { Remove-Item -LiteralPath $merged -Recurse -Force }
        New-Item -ItemType Directory -Force $merged | Out-Null
        foreach ($part in @("00 Core", "01 UBE")) {
            Get-ChildItem -LiteralPath (Join-Path $main $part) | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $merged -Recurse -Force }
        }
        $main = $merged
    }
    foreach ($pair in @(@($ModFolder, $main),
                        @($PbrFolder, (Join-Path $Out "package\pbr\$InstallResolution")))) {
        New-Item -ItemType Directory -Force -Path $pair[0] | Out-Null
        Get-ChildItem -LiteralPath $pair[0] | Where-Object { $_.Name -ne "meta.ini" } | Remove-Item -Recurse -Force
        Get-ChildItem -LiteralPath $pair[1] | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $pair[0] -Recurse -Force }
        Write-Host "Installed $InstallResolution to $($pair[0])"
    }
}
