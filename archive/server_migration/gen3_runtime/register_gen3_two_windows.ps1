[CmdletBinding()]
param(
  [Parameter(Mandatory=$true)][string]$RunDir,
  [Parameter(Mandatory=$true)][string]$Stage0,
  [Parameter(Mandatory=$true)][string]$Cache,
  [string]$Python=(Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")) '.venvs\xrd_test\Scripts\python.exe'),
  [switch]$DryRun
)
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
if((Get-TimeZone).Id -ne 'China Standard Time'){throw 'This exact schedule requires Beijing-local Windows time'}
if(Test-Path "$Root\STOP_BY_OWNER"){throw 'Owner stopped Gen3'}
if(-not (Test-Path $RunDir)){throw 'Run not prebound'}
$Auth=Join-Path $RunDir 'TRAINING_AUTH.json'
$j=Get-Content $Auth -Raw -Encoding UTF8|ConvertFrom-Json
$First=[datetime]::ParseExact($j.first_window_beijing,'yyyy-MM-dd',[Globalization.CultureInfo]::InvariantCulture).AddHours(1)
$Second=[datetime]::ParseExact($j.second_window_beijing,'yyyy-MM-dd',[Globalization.CultureInfo]::InvariantCulture).AddHours(1)
if($Second -ne $First.AddDays(1) -or $First -lt (Get-Date).AddMinutes(2)){throw 'Two unexpired, consecutive 01:00 windows are required'}
$env:PYTHONPATH="$Root;$(Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')) 'xrd_robustness\src')"
$Guard='import sys;from pathlib import Path;from gen3_formal_driver import bind_run;bind_run(*(Path(q) for q in sys.argv[1:5]))'
& $Python -B -c $Guard $RunDir $Auth $Stage0 $Cache
if($LASTEXITCODE -ne 0){throw 'Stage0/authorization/cache lock did not verify'}
$TaskName="AI4science-Gen3-$($j.run_id)"
if(Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue){throw 'Existing Gen3 task must be verified and not silently replaced'}
$Args1="-B -u ""$Root\gen3_night_supervisor.py"" --run ""$RunDir"" --auth ""$Auth"" --stage0 ""$Stage0"" --cache ""$Cache"""
$Action=New-ScheduledTaskAction -Execute $Python -Argument $Args1 -WorkingDirectory $Root
$OnceA=New-ScheduledTaskTrigger -Once -At $First
$OnceB=New-ScheduledTaskTrigger -Once -At $Second
$Setting=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 11) -WakeToRun
$Identity=[Security.Principal.WindowsIdentity]::GetCurrent().Name
$Principal=New-ScheduledTaskPrincipal -UserId $Identity -LogonType Interactive -RunLevel Limited
$Definition=New-ScheduledTask -Action $Action -Trigger @($OnceA,$OnceB) -Settings $Setting -Principal $Principal -Description 'Exactly two 01:00-12:00 Beijing windows; no delayed catch-up. Gen3 only.'
if($DryRun){$Definition | Select TaskName,Triggers,Actions,Settings;return}
New-Item -ItemType File -Path (Join-Path $RunDir 'schedule_registration.lock') -ErrorAction Stop | Out-Null
$out=Register-ScheduledTask -TaskName $TaskName -InputObject $Definition
if(-not $out){throw 'Task registration yielded no task'}
$Xml=Export-ScheduledTask -TaskName $TaskName
[IO.File]::WriteAllText((Join-Path $RunDir 'scheduled_task.xml'),$Xml)
$Live=Get-ScheduledTask -TaskName $TaskName
if($Live.Triggers.Count -ne 2 -or $Live.Settings.StartWhenAvailable -or $Live.Actions.Count -ne 1){Disable-ScheduledTask -TaskName $TaskName | Out-Null;throw 'Task verification failed; only this new Gen3 task disabled'}
Get-ScheduledTaskInfo -TaskName $TaskName
