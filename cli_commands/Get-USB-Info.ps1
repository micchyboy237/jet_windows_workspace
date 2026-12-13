Get-CimInstance Win32_USBHub | Select-Object Name, Status, Description

Get-CimInstance Win32_USBController | Select-Object Name, Status, Manufacturer

Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match '^USB' } | Select-Object Status, FriendlyName, InstanceId | Format-Table -AutoSize

Get-CimInstance CIM_USBDevice | Select-Object Name, DeviceID, USBVersion

Get-CimInstance Win32_USBHub | ForEach-Object {
    [PSCustomObject]@{
        Name = $_.Name
        Status = $_.Status
        Description = $_.Description
        DeviceID = $_.DeviceID
    }
} | Format-Table -AutoSize

Get-CimInstance Win32_USBController | Select-Object Name, Status
