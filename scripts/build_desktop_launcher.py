#!/usr/bin/env python3
"""
Generate custom multi-resolution `ncgnet.ico` and compile the stand-alone
native Windows launcher `NCG_Net_PC_Desktop.exe` using .NET `csc.exe`
(modeled after NeuronAI v3.0 PC Desktop; English default with 1-click Spanish toggle).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "ncgnet_app" / "static"
ICO_PATH = STATIC_DIR / "ncgnet.ico"
CS_PATH = ROOT / "scripts" / "NCGNetDesktop.cs"
EXE_PATH = ROOT / "NCG_Net_PC_Desktop.exe"
DESKTOP_BUNDLE = ROOT.parent / "NCG-Net-Desktop"

CSHARP_SOURCE = r"""
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("NCG-Net v1.1.0 PC Desktop")]
[assembly: AssemblyProduct("NCG-Net Multiscale Explorer")]
[assembly: AssemblyVersion("1.1.0.0")]
[assembly: AssemblyFileVersion("1.1.0.0")]

namespace NCGNetDesktop
{
    public class MainForm : Form
    {
        private Process serverProc;
        private int serverPort;
        private string serverUrl;
        private string rootDir;
        private string exportsDir;
        private Label lblTitle;
        private Label lblSub;
        private Label lblStatus;
        private Label lblFoot;
        private Button btnOpen;
        private Button btnExports;
        private Button btnManual;
        private Button btnBrowser;
        private Button btnLang;
        private bool isEs = false;
        private volatile bool serverReady = false;
        private volatile bool appOpenedOnce = false;

        public MainForm()
        {
            this.Text = "NCG-Net v1.1.0 — Multiscale EEG & Biophysics Explorer (Offline)";
            this.Size = new Size(718, 498);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.BackColor = Color.FromArgb(244, 246, 249);
            this.ForeColor = Color.FromArgb(30, 41, 59);
            this.FormBorderStyle = FormBorderStyle.FixedSingle;
            this.MaximizeBox = false;

            rootDir = ResolveProjectRoot();
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            if (Directory.Exists(Path.Combine(baseDir, "sample_eeg_files")) || baseDir.EndsWith("NCG-Net-Desktop", StringComparison.OrdinalIgnoreCase))
            {
                exportsDir = Path.Combine(baseDir, "NCG_Net_Reports");
            }
            else
            {
                exportsDir = Path.Combine(rootDir, "NCG_Net_Reports");
            }
            Directory.CreateDirectory(exportsDir);

            Panel header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 88,
                BackColor = Color.FromArgb(20, 40, 65)
            };
            lblTitle = new Label
            {
                Text = "NCG-Net v1.1.0 Offline — Multiscale Explorer",
                Font = new Font("Segoe UI", 15.0f, FontStyle.Bold),
                ForeColor = Color.White,
                AutoSize = true,
                Location = new Point(22, 14)
            };
            lblSub = new Label
            {
                Text = "CellGemma E4B (Apache 2.0) · NeuronAI (v3.0) · Bayesian EEG + HH+Ca2+",
                Font = new Font("Segoe UI", 9.2f),
                ForeColor = Color.FromArgb(199, 211, 227),
                AutoSize = true,
                Location = new Point(24, 48)
            };
            btnLang = new Button
            {
                Text = "Español",
                BackColor = Color.FromArgb(29, 78, 137),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.0f, FontStyle.Bold),
                Location = new Point(594, 24),
                Size = new Size(96, 36),
                Cursor = Cursors.Hand
            };
            btnLang.FlatAppearance.BorderColor = Color.FromArgb(147, 197, 253);
            btnLang.FlatAppearance.BorderSize = 1;
            btnLang.Click += (s, e) => ToggleLanguage();

            header.Controls.Add(lblTitle);
            header.Controls.Add(lblSub);
            header.Controls.Add(btnLang);
            this.Controls.Add(header);

            lblStatus = new Label
            {
                Text = "Starting local NCG-Net engine (CellGemma + NeuronAI)...",
                Font = new Font("Segoe UI", 10f, FontStyle.Bold),
                ForeColor = Color.FromArgb(146, 64, 14),
                AutoSize = true,
                Location = new Point(26, 108)
            };
            this.Controls.Add(lblStatus);

            btnOpen = CreateButton("1. OPEN NCG-NET v1.1.0 APPLICATION (Interactive Window)", Color.FromArgb(29, 78, 137), Color.White, new Point(26, 146), new Size(648, 54), 0, Color.Transparent);
            btnOpen.Click += (s, e) => OpenAppWhenReady();
            this.Controls.Add(btnOpen);

            btnExports = CreateButton("2. OPEN EXPORTED REPORTS FOLDER (.DOCX / .CSV / .PNG)", Color.White, Color.FromArgb(30, 41, 59), new Point(26, 214), new Size(648, 50), 1, Color.FromArgb(203, 213, 225));
            btnExports.Click += (s, e) => OpenExports();
            this.Controls.Add(btnExports);

            btnManual = CreateButton("3. OPEN STEP-BY-STEP USER GUIDE (EN / ES)", Color.White, Color.FromArgb(30, 41, 59), new Point(26, 278), new Size(648, 48), 1, Color.FromArgb(203, 213, 225));
            btnManual.Click += (s, e) => OpenManual();
            this.Controls.Add(btnManual);

            btnBrowser = CreateButton("4. OPEN IN DEFAULT WEB BROWSER", Color.FromArgb(27, 175, 122), Color.White, new Point(26, 340), new Size(648, 48), 0, Color.Transparent);
            btnBrowser.Click += (s, e) => OpenInDefaultBrowser();
            this.Controls.Add(btnBrowser);

            lblFoot = new Label
            {
                Text = "Keep this window open while working. Closing it shuts down the local server.",
                Font = new Font("Segoe UI", 8.5f),
                ForeColor = Color.FromArgb(82, 96, 109),
                AutoSize = true,
                Location = new Point(26, 412)
            };
            this.Controls.Add(lblFoot);

            this.Shown += (s, e) => StartBackendAsync();
        }

        private void ToggleLanguage()
        {
            isEs = !isEs;
            if (isEs)
            {
                this.Text = "NCG-Net v1.1.0 — Explorador EEG & Biofísica (Offline)";
                lblTitle.Text = "NCG-Net v1.1.0 Offline — Explorador Multiescala";
                lblSub.Text = "CellGemma E4B (Apache 2.0) · NeuronAI (v3.0) · Inversión Bayesiana EEG + HH+Ca2+";
                btnLang.Text = "English";
                btnOpen.Text = "1. ABRIR APLICACIÓN NCG-NET v1.1.0 (Ventana Interactiva)";
                btnExports.Text = "2. ABRIR CARPETA DE INFORMES EXPORTADOS (.DOCX / .CSV / .PNG)";
                btnManual.Text = "3. ABRIR MANUAL RÁPIDO PASO A PASO (ES / EN)";
                btnBrowser.Text = "4. ABRIR EN NAVEGADOR PREDETERMINADO";
                lblFoot.Text = "Mantenga esta ventana abierta mientras trabaja. Al cerrarla se detiene el servidor local.";
                lblStatus.Text = serverReady
                    ? "Servidor local activo en: " + serverUrl + " (NCG-Net v1.1.0 listo)"
                    : "Iniciando motor local NCG-Net (CellGemma + NeuronAI)...";
            }
            else
            {
                this.Text = "NCG-Net v1.1.0 — Multiscale EEG & Biophysics Explorer (Offline)";
                lblTitle.Text = "NCG-Net v1.1.0 Offline — Multiscale Explorer";
                lblSub.Text = "CellGemma E4B (Apache 2.0) · NeuronAI (v3.0) · Bayesian EEG + HH+Ca2+";
                btnLang.Text = "Español";
                btnOpen.Text = "1. OPEN NCG-NET v1.1.0 APPLICATION (Interactive Window)";
                btnExports.Text = "2. OPEN EXPORTED REPORTS FOLDER (.DOCX / .CSV / .PNG)";
                btnManual.Text = "3. OPEN STEP-BY-STEP USER GUIDE (EN / ES)";
                btnBrowser.Text = "4. OPEN IN DEFAULT WEB BROWSER";
                lblFoot.Text = "Keep this window open while working. Closing it shuts down the local server.";
                lblStatus.Text = serverReady
                    ? "Local server active at: " + serverUrl + " (NCG-Net v1.1.0 ready)"
                    : "Starting local NCG-Net engine (CellGemma + NeuronAI)...";
            }
        }

        private string GetTargetUrl()
        {
            if (string.IsNullOrEmpty(serverUrl)) return serverUrl;
            return isEs ? (serverUrl + "?lang=es") : serverUrl;
        }

        private string ResolveProjectRoot()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            DirectoryInfo parent = Directory.GetParent(baseDir);
            string parentPath = parent != null ? parent.FullName : baseDir;
            string[] candidates = new[]
            {
                baseDir,
                Path.Combine(baseDir, "ncg-net-v1.1.0"),
                parentPath,
                Path.Combine(parentPath, "ncg-net-v1.1.0"),
                @"C:\Users\CBM\Desktop\papers\paper52 - Antigravity\ncg-net-v1.1.0"
            };
            foreach (string c in candidates)
            {
                if (!string.IsNullOrEmpty(c) && File.Exists(Path.Combine(c, "ncgnet_app", "server.py")))
                {
                    return c;
                }
            }
            return baseDir;
        }

        private string ResolvePythonExe()
        {
            DirectoryInfo parent = Directory.GetParent(rootDir.TrimEnd('\\'));
            string parentPath = parent != null ? parent.FullName : rootDir;
            string[] candidates = new[]
            {
                Path.Combine(rootDir, ".venv", "Scripts", "python.exe"),
                Path.Combine(parentPath, "ncg-net-v1.0.0", ".venv", "Scripts", "python.exe"),
                Path.Combine(parentPath, ".venv", "Scripts", "python.exe"),
                @"C:\Users\CBM\Desktop\NeuronAI\NeuronAI_ofline\.venv\Scripts\python.exe"
            };
            foreach (string c in candidates)
            {
                if (File.Exists(c)) return c;
            }
            return "python";
        }

        private Button CreateButton(string text, Color bg, Color fg, Point loc, Size sz, int borderSize, Color borderColor)
        {
            Button b = new Button
            {
                Text = text, BackColor = bg, ForeColor = fg, FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.8f, FontStyle.Bold), Location = loc, Size = sz,
                Cursor = Cursors.Hand, TextAlign = ContentAlignment.MiddleLeft, Padding = new Padding(16, 0, 0, 0)
            };
            b.FlatAppearance.BorderSize = borderSize;
            if (borderSize > 0) b.FlatAppearance.BorderColor = borderColor;
            return b;
        }

        private int GetFreePort()
        {
            TcpListener l = new TcpListener(IPAddress.Loopback, 0);
            l.Start();
            int p = ((IPEndPoint)l.LocalEndpoint).Port;
            l.Stop();
            return p;
        }

        private bool ProbeLocalServer()
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(serverUrl + "api/health");
                req.Proxy = null;
                req.Timeout = 1500;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                {
                    return resp.StatusCode == HttpStatusCode.OK;
                }
            }
            catch
            {
                return false;
            }
        }

        private void StartBackendAsync()
        {
            Thread t = new Thread(() =>
            {
                try
                {
                    serverPort = GetFreePort();
                    serverUrl = string.Format("http://127.0.0.1:{0}/", serverPort);
                    string pyExe = ResolvePythonExe();
                    string runServerPy = Path.Combine(rootDir, "scripts", "run_ncgnet_server.py");

                    if (!File.Exists(runServerPy))
                    {
                        this.BeginInvoke((Action)(() =>
                        {
                            lblStatus.Text = "Could not find scripts\\run_ncgnet_server.py in " + rootDir;
                            lblStatus.ForeColor = Color.FromArgb(153, 27, 27);
                        }));
                        return;
                    }

                    ProcessStartInfo psi = new ProcessStartInfo
                    {
                        FileName = pyExe,
                        Arguments = string.Format("\"{0}\" --host 127.0.0.1 --port {1} --exports-dir \"{2}\"", runServerPy, serverPort, exportsDir),
                        WorkingDirectory = rootDir,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                    serverProc = Process.Start(psi);

                    for (int i = 0; i < 160; i++)
                    {
                        if (serverProc == null || serverProc.HasExited) break;
                        if (ProbeLocalServer()) { serverReady = true; break; }
                        Thread.Sleep(250);
                    }

                    this.BeginInvoke((Action)(() =>
                    {
                        if (serverReady)
                        {
                            lblStatus.Text = isEs
                                ? "Servidor local activo en: " + serverUrl + " (NCG-Net v1.1.0 listo)"
                                : "Local server active at: " + serverUrl + " (NCG-Net v1.1.0 ready)";
                            lblStatus.ForeColor = Color.FromArgb(22, 101, 52);
                            if (!appOpenedOnce)
                            {
                                appOpenedOnce = true;
                                OpenAppWindow();
                            }
                        }
                        else
                        {
                            lblStatus.Text = isEs
                                ? "No se pudo iniciar el servidor Python. Verifique .venv o dependencias."
                                : "Could not start local Python server. Verify .venv or dependencies.";
                            lblStatus.ForeColor = Color.FromArgb(153, 27, 27);
                        }
                    }));
                }
                catch (Exception ex)
                {
                    this.BeginInvoke((Action)(() =>
                    {
                        lblStatus.Text = "Error: " + ex.Message;
                        lblStatus.ForeColor = Color.FromArgb(153, 27, 27);
                    }));
                }
            });
            t.IsBackground = true;
            t.Start();
        }

        private void OpenAppWhenReady()
        {
            if (serverReady) { OpenAppWindow(); return; }
            lblStatus.Text = isEs ? "Esperando al servidor local para abrir NCG-Net..." : "Waiting for local server to open NCG-Net...";
            Thread waitT = new Thread(() =>
            {
                for (int i = 0; i < 160; i++)
                {
                    if (serverReady) { this.BeginInvoke((Action)(() => OpenAppWindow())); return; }
                    Thread.Sleep(200);
                }
            });
            waitT.IsBackground = true;
            waitT.Start();
        }

        private void OpenAppWindow()
        {
            string url = GetTargetUrl();
            if (string.IsNullOrEmpty(url)) return;
            appOpenedOnce = true;
            string[] browsers = new[]
            {
                @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                @"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                @"C:\Program Files\Google\Chrome\Application\chrome.exe"
            };
            foreach (string b in browsers)
            {
                if (File.Exists(b))
                {
                    Process.Start(b, "--app=" + url);
                    return;
                }
            }
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }
        }

        private void OpenInDefaultBrowser()
        {
            if (!serverReady || string.IsNullOrEmpty(serverUrl)) { OpenAppWhenReady(); return; }
            try { Process.Start(new ProcessStartInfo(GetTargetUrl()) { UseShellExecute = true }); }
            catch (Exception ex) { MessageBox.Show("Could not open browser: " + ex.Message, "NCG-Net v1.1.0"); }
        }

        private void OpenExports()
        {
            Directory.CreateDirectory(exportsDir);
            Process.Start("explorer.exe", "\"" + exportsDir + "\"");
        }

        private void OpenManual()
        {
            if (serverReady && !string.IsNullOrEmpty(serverUrl))
            {
                try { Process.Start(new ProcessStartInfo(serverUrl + "static/Manual_NCG_Net.html") { UseShellExecute = true }); return; } catch { }
            }
            string localMan = Path.Combine(rootDir, "ncgnet_app", "static", "Manual_NCG_Net.html");
            if (File.Exists(localMan))
            {
                Process.Start(new ProcessStartInfo(localMan) { UseShellExecute = true });
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            try { if (serverProc != null && !serverProc.HasExited) serverProc.Kill(); } catch { }
            base.OnFormClosing(e);
        }

        [STAThread]
        static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm());
        }
    }
}
"""


def generate_icon() -> None:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (256, 256), (20, 40, 65, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((12, 12, 244, 244), radius=44, fill=(20, 40, 65, 255), outline=(27, 175, 122, 255), width=10)
    draw.ellipse((46, 48, 210, 208), outline=(199, 211, 227, 255), width=7)
    pts = [(88, 92), (168, 92), (76, 134), (128, 122), (180, 134), (98, 172), (158, 172)]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if (i + j) % 2 == 0:
                draw.line([pts[i], pts[j]], fill=(29, 78, 137, 220), width=4)
    for px, py in pts:
        draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(27, 175, 122, 255), outline=(255, 255, 255, 255), width=3)
    img.save(ICO_PATH, format="ICO", sizes=[(256, 256), (64, 64), (48, 48), (32, 32), (16, 16)])


def main() -> None:
    generate_icon()
    CS_PATH.write_text(CSHARP_SOURCE.strip(), encoding="utf-8")
    csc = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
    if not csc.exists():
        raise FileNotFoundError(f"C# compiler not found at {csc}")
    cmd = [
        str(csc),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        f"/out:{EXE_PATH}",
        f"/win32icon:{ICO_PATH}",
        "/r:System.dll",
        "/r:System.Drawing.dll",
        "/r:System.Windows.Forms.dll",
        str(CS_PATH),
    ]
    subprocess.run(cmd, check=True)
    print(f"OK: Compiled launcher at {EXE_PATH} ({EXE_PATH.stat().st_size} bytes)")
    if DESKTOP_BUNDLE.exists():
        dst_exe = DESKTOP_BUNDLE / "NCG_Net_PC_Desktop.exe"
        shutil.copy2(EXE_PATH, dst_exe)
        print(f"OK: Synced launcher to {dst_exe}")


if __name__ == "__main__":
    main()
