# Register/status/disable only the dedicated V11 paired-380 daily task.
# Installation requires an already valid Stage 0 and distinct owner start approval.
param(
  [ValidateSet("Status","Preview","Install","Disable")]
  [string]$Mode="Status",
  [string]$RepoRoot=(Join-Path $PSScriptRoot ".."),
  [string]$PythonExe=(Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..")) ".venvs\xrd_test\Scripts\python.exe"),
  [string]$Approval,
  [string]$Stage0
)
$ErrorActionPreference="Stop"
$taskName="AI4science-V11-Paired380"
$root=(Resolve-Path $RepoRoot).Path
$task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if($Mode -eq "Status"){
  if($task){
    $info=Get-ScheduledTaskInfo -TaskName $taskName
    [pscustomobject]@{Task=$taskName;State=[string]$task.State;Last=$info.LastRunTime;Next=$info.NextRunTime;Result=$info.LastTaskResult}|ConvertTo-Json -Compress
  } else { Write-Output "NOT_INSTALLED: $taskName" }
  exit 0
}
if($Mode -eq "Preview"){
  $trigger=New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours(1))
  $settings=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 11) -StartWhenAvailable -DontStopIfGoingOnBatteries
  if(!$settings.DisallowStartIfOnBatteries -or $settings.StopIfGoingOnBatteries){throw "unexpected battery task settings"}
  [pscustomobject]@{Status="PREVIEW_ONLY_NOT_INSTALLED"; DailyAt="01:00"; MultipleInstances=[string]$settings.MultipleInstances; DisallowStartIfOnBatteries=$settings.DisallowStartIfOnBatteries; StopIfGoingOnBatteries=$settings.StopIfGoingOnBatteries; TaskPresent=[bool]$task}|ConvertTo-Json -Compress
  exit 0
}
if($Mode -eq "Disable"){
  if($task){ Disable-ScheduledTask -TaskName $taskName | Out-Null; Write-Output "DISABLED: $taskName" }
  else { Write-Output "NOT_INSTALLED: $taskName" }
  exit 0
}
if($task){ throw "Refusing to overwrite existing task $taskName" }
if(-not $Approval -or -not $Stage0){ throw "Install requires both Stage 0 and distinct owner approval paths" }
$approvalPath=(Resolve-Path $Approval).Path
$stage0Path=(Resolve-Path $Stage0).Path
$git=(Get-Command git -ErrorAction Stop).Source
$head=& $git -C $root rev-parse HEAD
if($LASTEXITCODE -ne 0){ throw "Cannot resolve repository HEAD" }
if((& $git -C $root status --porcelain)){ throw "Repository worktree must be clean before scheduling" }
$python=(Resolve-Path $PythonExe).Path
if(-not (Test-Path -LiteralPath $python -PathType Leaf)){ throw "Pinned Python executable unavailable" }
$campaign=Join-Path $root "server_migration\phase2380_campaign.py"
$preflight=@(& $python $campaign --validate-launch --backend gpu-native-gen2 --approval $approvalPath --stage0 $stage0Path 2>&1)
if($LASTEXITCODE -ne 0){ throw ("Launch authorization validation failed: "+($preflight -join [Environment]::NewLine)) }
if(($preflight -join [Environment]::NewLine) -notmatch [regex]::Escape($head)){ throw "Validated source commit differs from scheduled HEAD" }
$python=(Resolve-Path $python).Path
$argumentLine='"'+$campaign+'" --run --backend gpu-native-gen2 --approval "'+$approvalPath+'" --stage0 "'+$stage0Path+'"'
$action=New-ScheduledTaskAction -Execute $python -Argument $argumentLine -WorkingDirectory $root
$trigger=New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours(1))
$principal=New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
$settings=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 11) -StartWhenAvailable -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description "Owner-approved local V11 paired-380; runner enforces 01:00-10:58 window, source-bound receipt, budget, AC and resumable checkpoints." | Out-Null
Write-Output "INSTALLED: $taskName (daily 01:00 Windows-local; interactive logged-on user; no immediate run)"
