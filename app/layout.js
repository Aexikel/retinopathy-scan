import { Geist } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

export const metadata = {
  title: "Retinopathy Scan",
  description: "Estimates the stage of diabetic retinopathy from a retinal photo, entirely in your browser.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} bg-stone-50 font-sans text-stone-900 antialiased`}>
        {children}
      </body>
    </html>
  );
}
