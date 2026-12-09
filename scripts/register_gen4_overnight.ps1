[CmdletBinding()]
param(
  [Parameter(Mandatory=$true)][string]$RunDir,
  [Parameter(Mandatory=$true)][string]$Stage0,
  [Parameter(Mandatory=$true)][string]$Cache,
  [string]$ProjectRoot='E:\AI4science',
  [string]$Python='E:\AI4science\.venvs\xrd_test\Scripts\python.exe',
  [switch]$DryRun
)
$ErrorActionPreference='Stop'
if((Get-TimeZone).Id -ne 'China Standard Time'){throw 'This exact schedule requires Beijing-local Windows time'}
$StopFile=Join-Path $ProjectRoot '_local\gen4_multitask_physics_20261209\STOP_BY_OWNER'
if(Test-Path $StopFile){throw 'Owner stopped Gen4'}
if(-not (Test-Path $RunDir)){throw 'Run directory not prebound'}
$Auth=Join-Path $RunDir 'TRAINING_AUTH.json'
$j=Get-Content $Auth -Raw -Encoding UTF8 | ConvertFrom-Json
$First=[datetime]::ParseExact($j.first_window_beijing,'yyyy-MM-dd',[Globalization.CultureInfo]::InvariantCulture).AddHours(1)
$Second=[datetime]::ParseExact($j.second_window_beijing,'yyyy-MM-dd',[Globalization.CultureInfo]::InvariantCulture).AddHours(1)
if($Second -ne $First.AddDays(1) -or $First -lt (Get-Date).AddMinutes(2)){throw 'Two unexpired, consecutive 01:00 windows are required'}

$env:PYTHONPATH="$ProjectRoot\xrd_robustness\src;$ProjectRoot\_local\informedxrd_primary_20261207\official\deps"
$Guard='import sys;from pathlib import Path;from xrd_robustness.gen4.night_supervisor import verify_gen4_binding;verify_gen4_binding(*(Path(q) for q in sys.argv[1:5]))'
& $Python -B -c $Guard $RunDir $Auth $Stage0 $Cache
if($LASTEXITCODE -ne 0){throw 'Gen4 Stage0/authorization/cache lock verification failed'}

$TaskName="AI4science-Gen4-$($j.run_id)"
if(Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue){throw "Existing Gen4 task $TaskName must be verified and not silently replaced"}

$Args1="-B -u -m xrd_robustness.gen4.night_supervisor --run `"$RunDir`" --auth `"$Auth`" --stage0 `"$Stage0`" --cache `"$Cache`" --project-root `"$ProjectRoot`""
$Action=New-ScheduledTaskAction -Execute $Python -Argument $Args1 -WorkingDirectory "$ProjectRoot\xrd_robustness\src"
$OnceA=New-ScheduledTaskTrigger -Once -At $First
$OnceB=New-ScheduledTaskTrigger -Once -At $Second
$Setting=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 11) -WakeToRun
$Identity=[Security.Principal.WindowsIdentity]::GetCurrent().Name
$Principal=New-ScheduledTaskPrincipal -UserId $Identity -LogonType Interactive -RunLevel Limited
$Definition=New-ScheduledTask -Action $Action -Trigger @($OnceA,$OnceB) -Settings $Setting -Principal $Principal -Description "Gen4 ($($j.backbone)) two 01:00-12:00 Beijing windows + default Synthetic Test + approved InformedXRD/AlphaDiff comparison; no delayed catch-up."

if($DryRun){
  $Definition | Select-Object Description, Triggers, Actions, Settings | Format-List
  return
}
New-Item -ItemType File -Path (Join-Path $RunDir 'schedule_registration.lock') -ErrorAction Stop | Out-Null
$out=Register-ScheduledTask -TaskName $TaskName -InputObject $Definition
if(-not $out){throw 'Task registration yielded no task'}
$Xml=Export-ScheduledTask -TaskName $TaskName
[IO.File]::WriteAllText((Join-Path $RunDir 'scheduled_task.xml'),$Xml)
$Live=Get-ScheduledTask -TaskName $TaskName
if($Live.Triggers.Count -ne 2 -or $Live.Settings.StartWhenAvailable -or $Live.Actions.Count -ne 1){
  Disable-ScheduledTask -TaskName $TaskName | Out-Null
  throw 'Task verification failed; disabled new Gen4 task'
}
Get-ScheduledTaskInfo -TaskName $TaskName
