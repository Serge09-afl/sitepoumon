import "./globals.css";

export const metadata = {
  title: "Radio du poumon : détection de pneumonie par IA (outil pédagogique)",
  description:
    "Démonstration pédagogique : un réseau de neurones ResNet18 analyse une radiographie thoracique directement dans votre navigateur. L’image ne quitte jamais votre appareil.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="fr">
      <body>{children}</body>
    </html>
  );
}
