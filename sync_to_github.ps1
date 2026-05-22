param(
    [string]$Message = "Sync denoise project"
)

$ErrorActionPreference = "Stop"

git config user.name "zhusixuan69-stack"
git config user.email "278279799+zhusixuan69-stack@users.noreply.github.com"

$remoteExists = (git remote) -contains "origin"

if (-not $remoteExists) {
    git remote add origin "https://github.com/zhusixuan69-stack/project.git"
} else {
    git remote set-url origin "https://github.com/zhusixuan69-stack/project.git"
}

git add .gitignore *.m *.ipynb *.wav *.docx sync_to_github.ps1

$status = git status --porcelain
if ($status) {
    git commit -m $Message
} else {
    Write-Host "No local changes to commit."
}

git branch -M main
git push -u origin main
