' Drag .sldprt / .sldasm files onto this file. An .stl is saved next to each one, using your installed SolidWorks.
' Aero 3D calls it as: cscript //nologo "this.vbs" "part.sldprt" /out:"C:\temp\x.stl"  (one part, chosen output path)
' Parts you already have open are used as-is and never closed, so unsaved edits are safe.
Set args = WScript.Arguments.Unnamed
If args.Count = 0 Then
  MsgBox "Drag .sldprt / .sldasm files onto this file.", 64, "Aero 3D converter"
  WScript.Quit 1
End If
outArg = WScript.Arguments.Named("out")
Set sw = CreateObject("SldWorks.Application")
Set fso = CreateObject("Scripting.FileSystemObject")
report = "": failed = False
For Each p In args
  full = fso.GetAbsolutePathName(p)
  ext = LCase(fso.GetExtensionName(full))
  t = 0: If ext = "sldprt" Then t = 1
  If ext = "sldasm" Then t = 2
  If t = 0 Then
    report = report & "Skipped (not a part/assembly): " & full & vbLf: failed = True
  Else
    Set doc = sw.GetOpenDocumentByName(full)
    already = Not (doc Is Nothing)
    e = CLng(0): w = CLng(0) ' SolidWorks needs Long for its ByRef error args
    If Not already Then Set doc = sw.OpenDoc(full, t)
    If doc Is Nothing Then
      report = report & "Could not open in SolidWorks: " & full & vbLf: failed = True
    Else
      outp = fso.BuildPath(fso.GetParentFolderName(full), fso.GetBaseName(full) & ".stl")
      If outArg <> "" Then outp = outArg
      e = doc.SaveAs3(outp, 0, 1): ok = (e = 0) ' 1 = silent; exporting to STL never changes the SolidWorks file
      If Not already Then sw.CloseDoc doc.GetTitle
      If ok Then report = report & "OK  " & outp & vbLf Else report = report & "FAILED (error " & e & ", part may have no solid body): " & full & vbLf: failed = True
    End If
  End If
Next
If LCase(fso.GetFileName(WScript.FullName)) = "cscript.exe" Then WScript.Echo report Else MsgBox report, 64, "Aero 3D converter"
If failed Then WScript.Quit 2
