# Adds native, zero-click slide-open transitions & staggered Fade entrance animations via PowerPoint COM.
# Every animation uses msoAnimTriggerWithPrevious (2) so ZERO extra clicks are ever needed during the 2-minute talk!
param(
    [string]$PptxPath = (Join-Path $PSScriptRoot "stray_p4_tr_ka.pptx")
)

$ErrorActionPreference = "Stop"
$absPath = (Resolve-Path $PptxPath).Path

# PowerPoint COM enum constants
$ppEffectFadeSmoothly     = 3849
$msoAnimEffectFade        = 10
$msoAnimTriggerWithPrev   = 2

# Staggered delays (seconds) per wave_<k> — crisp <0.85s total reveal on slide open
$waveDelays = @{
    1 = 0.05
    2 = 0.22
    3 = 0.38
    4 = 0.52
}
$fadeDuration = 0.38

$ppt = New-Object -ComObject PowerPoint.Application
try {
    $pres = $ppt.Presentations.Open($absPath, $false, $false, $false)
    $totalEffects = 0
    $onClickCount = 0

    foreach ($slide in $pres.Slides) {
        # Smooth Fade transition between every slide (0.35s)
        $slide.SlideShowTransition.EntryEffect = $ppEffectFadeSmoothly
        $slide.SlideShowTransition.Duration = 0.35

        # Clear any existing effects first (idempotent)
        $seq = $slide.TimeLine.MainSequence
        while ($seq.Count -gt 0) {
            $seq.Item(1).Delete()
        }

        # Group shapes by wave_<k> and animate strictly WithPrevious (no clicks!)
        for ($w = 1; $w -le 4; $w++) {
            $prefix = "wave_${w}_"
            $delay = [single]$waveDelays[$w]
            foreach ($shape in $slide.Shapes) {
                if ($shape.Name -like "$prefix*") {
                    $eff = $seq.AddEffect($shape, $msoAnimEffectFade, 0, $msoAnimTriggerWithPrev)
                    $eff.Timing.Duration = [single]$fadeDuration
                    $eff.Timing.TriggerDelayTime = $delay
                    $totalEffects++
                    if ($eff.Timing.TriggerType -eq 1) { $onClickCount++ }
                }
            }
        }
    }

    $pres.Save()
    $pres.Close()
    Write-Output "Applied smooth Fade transitions + $totalEffects auto slide-open Fade effects (OnClick count: $onClickCount) to $absPath"
}
finally {
    $ppt.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) | Out-Null
}
