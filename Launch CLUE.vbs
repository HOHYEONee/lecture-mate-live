Option Explicit

Dim shell, files, root, interpreter
Set shell = CreateObject("WScript.Shell")
Set files = CreateObject("Scripting.FileSystemObject")
root = files.GetParentFolderName(WScript.ScriptFullName)
interpreter = files.BuildPath(root, ".venv312\Scripts\pythonw.exe")

If Not files.FileExists(interpreter) Then
    Fail "The .venv312 Python interpreter could not be found."
End If

On Error Resume Next
shell.CurrentDirectory = root
If Err.Number <> 0 Then Fail "The project working directory could not be set."
shell.Run Chr(34) & interpreter & Chr(34) & " -m desktop_app.main --service", 1, False
If Err.Number <> 0 Then Fail "The Python interpreter could not be started."
On Error GoTo 0

Sub Fail(message)
    Dim log
    On Error Resume Next
    Set log = files.CreateTextFile(files.BuildPath(root, "clue-launch.log"), True)
    log.WriteLine Now & " " & message
    log.Close
    MsgBox message, vbExclamation, "CLUE"
    WScript.Quit 1
End Sub

