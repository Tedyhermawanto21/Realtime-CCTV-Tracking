import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
});

export const metadata: Metadata = {
  title: "Tedy Hermawanto — Real-Time CCTV Computer Vision Portfolio",
  description:
    "Interactive Machine Learning & Computer Vision portfolio featuring real-time CCTV object detection, multi-object live tracking, and virtual line-crossing analytics powered by custom fine-tuned YOLO11 ONNX models.",
  metadataBase: new URL("https://tedyhermawanto.my.id"),
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id" className={`${inter.variable} ${jetbrainsMono.variable} dark`}>
      <body className="min-h-screen bg-[#060911] text-slate-200 antialiased selection:bg-cyan-500/30 selection:text-cyan-200">
        {children}
      </body>
    </html>
  );
}
