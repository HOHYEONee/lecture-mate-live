Option Explicit

Const RepairRequired = 10, ModelsMissing = 11
Dim shell, files, root, interpreter, python, setup, status, command, runError
Set shell = CreateObject("WScript.Shell")
Set files = CreateObject("Scripting.FileSystemObject")
root = files.GetParentFolderName(WScript.ScriptFullName)
interpreter = files.BuildPath(root, ".venv312\Scripts\pythonw.exe")
python = files.BuildPath(root, ".venv312\Scripts\python.exe")
setup = files.BuildPath(root, "scripts\setup-demo.ps1")

On Error Resume Next
shell.CurrentDirectory = root
If Err.Number <> 0 Then Fail "The project working directory could not be set."
On Error GoTo 0

If Not files.FileExists(setup) Or Not files.FileExists(files.BuildPath(root, "desktop_app\main.py")) Then
    Fail "Extract the entire CLUE folder and keep this launcher beside the scripts folder."
End If

status = RepairRequired
If files.FileExists(interpreter) And files.FileExists(python) Then
    status = LaunchApp()
    If status <> 0 And status <> RepairRequired And status <> ModelsMissing Then
        Dim startupError
        startupError = runError
        If RunCommand(Quoted(python) & " -c " & Quoted("pass"), 0) <> 0 Then status = RepairRequired
        runError = startupError
    End If
End If

If status = RepairRequired Or status = ModelsMissing Then
    LogLine "Installation check returned " & status & ". Starting setup. " & runError
    command = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File " & Quoted(setup) & " -FromLauncher"
    If status = ModelsMissing Then command = command & " -ModelsOnly"
    status = RunCommand(command, 1)
    If status <> 0 Then
        Fail "CLUE setup failed (exit " & status & "). " & runError & vbCrLf & _
             "See clue-launch.log for the failing step. Check Python 3.12 x64, " & _
             "your NVIDIA driver, network connection, folder permissions and free disk space, then run this launcher again."
    End If
    LogLine "Setup completed. Starting CLUE."
    status = LaunchApp()
    If status = RepairRequired Or status = ModelsMissing Then
        Fail "CLUE setup finished but the installation check still failed (exit " & status & "). " & _
             runError & vbCrLf & "See clue.log for the missing files and clue-launch.log for setup details."
    End If
End If

If status <> 0 Then
    Fail "CLUE could not start or exited unexpectedly (exit " & status & "). " & runError & vbCrLf & _
         "See clue.log for the startup error."
End If

Function LaunchApp()
    LaunchApp = RunCommand(Quoted(interpreter) & " -m desktop_app.main --service --launcher", 1)
End Function

Function Quoted(value)
    Quoted = Chr(34) & value & Chr(34)
End Function

Function RunCommand(value, windowStyle)
    On Error Resume Next
    runError = ""
    RunCommand = shell.Run(value, windowStyle, True)
    If Err.Number <> 0 Then
        runError = "Windows error " & Err.Number & "."
        RunCommand = -1
    End If
End Function

Sub LogLine(message)
    Dim log, stamp
    On Error Resume Next
    stamp = Now
    Set log = files.OpenTextFile(files.BuildPath(root, "clue-launch.log"), 8, True, 0)
    log.WriteLine Year(stamp) & "-" & Right("0" & Month(stamp), 2) & "-" & Right("0" & Day(stamp), 2) & _
                  " " & Right("0" & Hour(stamp), 2) & ":" & Right("0" & Minute(stamp), 2) & _
                  ":" & Right("0" & Second(stamp), 2) & " " & message
    log.Close
End Sub

Sub Fail(message)
    LogLine message
    MsgBox message, vbExclamation, "CLUE"
    WScript.Quit 1
End Sub
