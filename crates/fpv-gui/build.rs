fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed=assets/icon.ico");
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "FPV Audio Mux");
        res.set(
            "FileDescription",
            "FPV Audio Mux — DJI O4 无损物理声学配音与黑匣子工具",
        );
        res.set("OriginalFilename", "FPVAudioMux.exe");
        if let Err(e) = res.compile() {
            println!("cargo:warning=winresource compile skipped: {e}");
        }
    }
}
