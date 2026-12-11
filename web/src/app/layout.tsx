import type { Metadata } from "next";
import { Bricolage_Grotesque, Instrument_Sans } from "next/font/google";
import "../styles/globals.css";

const disp = Bricolage_Grotesque({ subsets: ["latin"], variable: "--f-disp" });
const body = Instrument_Sans({ subsets: ["latin"], variable: "--f-body" });

export const metadata: Metadata = {
  title: "DeepfakeForensic AI",
  description: "Multi-backbone deepfake detection for videos and portraits",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${disp.variable} ${body.variable}`}>
      <body>{children}</body>
    </html>
  );
}
