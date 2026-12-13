<#
.SYNOPSIS
    Retrieves detailed monitor information including physical dimensions, resolution, and refresh rate.
.DESCRIPTION
    Combines WMI EDID data with Win32_VideoController to show hardware specs 
    and current Windows display settings without garbled text.
#>

function Get-MonitorInfo {
    # 1. Get Physical Monitor Data (EDID)
    $basicParams = Get-WmiObject -Namespace root\wmi -Class WMIMonitorBasicDisplayParams -ErrorAction SilentlyContinue
    
    # 2. Get Current Display Settings (Resolution/Refresh Rate)
    $videoControllers = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue

    if (-not $basicParams) {
        Write-Host "No monitor information found." -ForegroundColor Red
        return
    }

    foreach ($monitor in $basicParams) {
        # Filter only active monitors
        if ($monitor.Active -eq $false) { continue }

        # --- Calculations ---
        $hCm = $monitor.MaxHorizontalImageSize
        $vCm = $monitor.MaxVerticalImageSize
        $diagonalInches = "N/A"
        $aspectRatio = "N/A"

        if ($hCm -and $vCm) {
            $diagonalCm = [Math]::Sqrt([Math]::Pow($hCm, 2) + [Math]::Pow($vCm, 2))
            $diagonalInches = "{0:N1}""" -f ($diagonalCm / 2.54)
            
            # GCD for Aspect Ratio
            $a = $hCm; $b = $vCm
            while ($b -ne 0) { $temp = $b; $b = $a % $b; $a = $temp }
            $aspectRatio = "$($hCm/$a):$($vCm/$a)"
        }

        # Get current resolution from the first active video controller
        # Note: In multi-monitor setups, this might show the primary monitor's stats for all entries
        $currentRes = $videoControllers | Select-Object -First 1

        # --- Output Object ---
        [PSCustomObject]@{
            "Physical Size"      = $diagonalInches
            "Dimensions (cm)"    = "${hCm}cm x ${vCm}cm"
            "Aspect Ratio"       = $aspectRatio
            "Current Resolution" = if ($currentRes) { "$($currentRes.CurrentHorizontalResolution) x $($currentRes.CurrentVerticalResolution)" } else { "N/A" }
            "Refresh Rate (Hz)"  = if ($currentRes) { $currentRes.CurrentRefreshRate } else { "N/A" }
            "Color Depth"        = if ($currentRes) { "$($currentRes.CurrentBitsPerPixel)-bit" } else { "N/A" }
            "Video Input"        = if ($monitor.VideoInputType -eq 1) { "Digital" } else { "Analog" }
        }
    }
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "       Monitor Info (Hardware + Settings)      " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Get-MonitorInfo | Format-List