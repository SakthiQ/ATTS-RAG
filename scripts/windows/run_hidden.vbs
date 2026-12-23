' Runs a program with no window and passes its exit code on. Used by the scheduled tasks: closing the console
' window of a running task ends the program in the middle of its work.
' Usage: wscript.exe //B //Nologo run_hidden.vbs <program> [arguments...]
Option Explicit
Dim shell, i, command
If WScript.Arguments.Count = 0 Then WScript.Quit 87
For i = 0 To WScript.Arguments.Count - 1
    command = command & """" & WScript.Arguments(i) & """ "
Next
Set shell = CreateObject("WScript.Shell")
WScript.Quit shell.Run(Trim(command), 0, True)
