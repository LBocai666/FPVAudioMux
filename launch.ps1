param(
    [switch]$SelfTest
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "FPV Audio Mux"

try {
    $appDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $serverPy = Join-Path $appDir "server.py"
    if (-not (Test-Path $serverPy)) {
        throw "找不到服务端文件: $serverPy"
    }

    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        throw "未找到 python 命令，请确认 Python 已加入系统 PATH"
    }

    # Check if an existing instance is already serving on 18765
    $port = 18765
    $alreadyRunning = $false
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$port/api/env" -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $alreadyRunning = $true
        }
    } catch {}

    if ($SelfTest) {
        Write-Host "[自检通过] PowerShell 入口与路径解析正常: $serverPy" -ForegroundColor Green
        exit 0
    }

    if ($alreadyRunning) {
        $url = "http://127.0.0.1:$port"
        Write-Host "检测到 FPV Audio Mux 已在运行，直接打开网页: $url" -ForegroundColor Green
        Start-Process $url
        Start-Sleep -Seconds 2
        exit 0
    }

    # Find free port starting from 18765
    for ($p = 18765; $p -lt 18795; $p++) {
        $listener = $null
        try {
            $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $p)
            $listener.Start()
            $listener.Stop()
            $port = $p
            break
        } catch {
            if ($listener) { try { $listener.Stop() } catch {} }
        }
    }

    $url = "http://127.0.0.1:$port"
    Write-Host "========================================" -ForegroundColor DarkGray
    Write-Host "  FPV Audio Mux 本地无损注音工作台" -ForegroundColor Cyan
    Write-Host "  控制台地址: $url" -ForegroundColor Green
    Write-Host "  保持本窗口开启；用完直接关闭即可停止" -ForegroundColor Gray
    Write-Host "========================================" -ForegroundColor DarkGray

    # Start server process and open browser once ready
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $pyCmd.Source
    $psi.Arguments = "`"$serverPy`" $port"
    $psi.WorkingDirectory = $appDir
    $psi.UseShellExecute = $false
    $proc = [System.Diagnostics.Process]::Start($psi)

    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        if ($proc.HasExited) {
            throw "本地服务启动失败，退出码: $($proc.ExitCode)"
        }
        try {
            $r = Invoke-WebRequest -Uri "$url/api/env" -UseBasicParsing -TimeoutSec 1
            if ($r.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {}
        Start-Sleep -Milliseconds 300
    }

    if (-not $ready) {
        throw "等待本地服务响应超时 ($url)"
    }

    Write-Host "服务已就绪，正在打开浏览器..." -ForegroundColor Green
    Start-Process $url
    $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) {
        throw "服务端异常退出，退出码: $($proc.ExitCode)"
    }
} catch {
    Write-Host ""
    Write-Host "[错误] $($_.Exception.Message)" -ForegroundColor Red
    if ($_.InvocationInfo -and $_.InvocationInfo.PositionMessage) {
        Write-Host $_.InvocationInfo.PositionMessage -ForegroundColor DarkRed
    }
    Read-Host "按回车键退出"
    exit 1
}