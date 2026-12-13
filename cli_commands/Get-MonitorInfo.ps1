function Get-MonitorInfo {
    $basicParams = Get-WmiObject -Namespace root\wmi -Class WMIMonitorBasicDisplayParams -ErrorAction SilentlyContinue
    $monitorIDs = Get-WmiObject -Namespace root\wmi -Class WmiMonitorID -ErrorAction SilentlyContinue
    $videoControllers = Get-CimInstance Win32_VideoController

    foreach ($monitor in $basicParams) {
        if ($monitor.Active -eq $false) { continue }

        $idInfo = $monitorIDs | Where-Object { $_.InstanceName -eq $monitor.InstanceName }
        
        # Get current settings from the video controller
        $currentRes = $videoControllers | Select-Object -First 1
        
        # Calculations
        $hCm = $monitor.MaxHorizontalImageSize
        $vCm = $monitor.MaxVerticalImageSize
        $diagonalInches = "N/A"
        $aspectRatio = "N/A"

        if ($hCm -and $vCm) {
            $diagonalCm = [Math]::Sqrt([Math]::Pow($hCm, 2) + [Math]::Pow($vCm, 2))
            $diagonalInches = "{0:N1}""" -f ($diagonalCm / 2.54)
            
            $a = $hCm; $b = $vCm
            while ($b -ne 0) { $temp = $b; $b = $a % $b; $a = $temp }
            $aspectRatio = "$($hCm/$a):$($vCm/$a)"
        }

        # Decoding Strings
        $userFriendlyName = ""
        if ($idInfo.UserFriendlyName) {
            $userFriendlyName = [System.Text.Encoding]::Unicode.GetString($idInfo.UserFriendlyName).TrimEnd("`0")
        }

        [PSCustomObject]@{
            "Monitor Name"       = if ($userFriendlyName) { $userFriendlyName } else { "Generic PnP Monitor" }
            "Physical Size"      = $diagonalInches
            "Aspect Ratio"       = $aspectRatio
            "Current Resolution" = "$($currentRes.CurrentHorizontalResolution) x $($currentRes.CurrentVerticalResolution)"
            "Current Refresh"    = "$($currentRes.CurrentRefreshRate) Hz"
            "Video Input"        = if ($monitor.VideoInputType -eq 1) { "Digital" } else { "Analog" }
        }
    }
}

Get-MonitorInfo | Format-List