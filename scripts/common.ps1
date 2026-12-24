function Assert-UnderWorkspace {
    param(
        [string]$PathToCheck,
        [string]$Workspace
    )

    $resolvedWorkspace = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $Workspace).Path)
    $resolvedWorkspace = $resolvedWorkspace.TrimEnd(
        [System.IO.Path]::DirectorySeparatorChar,
        [System.IO.Path]::AltDirectorySeparatorChar
    )
    $resolvedPath = if ([System.IO.Path]::IsPathRooted($PathToCheck)) {
        [System.IO.Path]::GetFullPath($PathToCheck)
    } else {
        [System.IO.Path]::GetFullPath((Join-Path $resolvedWorkspace $PathToCheck))
    }
    $workspacePrefix = $resolvedWorkspace + [System.IO.Path]::DirectorySeparatorChar
    if (
        [string]::Equals($resolvedPath, $resolvedWorkspace, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not $resolvedPath.StartsWith($workspacePrefix, [System.StringComparison]::OrdinalIgnoreCase)
    ) {
        throw "Refusing to write outside workspace: $PathToCheck"
    }
    return $resolvedPath
}
