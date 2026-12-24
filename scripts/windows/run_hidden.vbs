' Runs a program with no window and passes its exit code on. Used by the scheduled tasks: closing the console
' window of a running task ends the program in the middle of its work.
' Usage: wscript.exe //B //Nologo run_hidden.vbs [NAME=value...] <program> [arguments...]
' Leading NAME=value arguments become environment variables of the program.
Option Explicit
Dim shell, i, first, at, command
If WScript.Arguments.Count = 0 Then WScript.Quit 87
Set shell = CreateObject("WScript.Shell")
first = 0
Do While first < WScript.Arguments.Count - 1
    at = InStr(WScript.Arguments(first), "=")
    If at < 2 Or InStr(WScript.Arguments(first), "\") > 0 Then Exit Do
    shell.Environment("Process")(Left(WScript.Arguments(first), at - 1)) = Mid(WScript.Arguments(first), at + 1)
    first = first + 1
Loop
For i = first To WScript.Arguments.Count - 1
    command = command & """" & WScript.Arguments(i) & """ "
Next
WScript.Quit shell.Run(Trim(command), 0, True)
