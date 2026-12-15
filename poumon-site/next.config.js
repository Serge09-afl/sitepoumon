/** @type {import('next').NextConfig} */
const nextConfig = {
  async headers() {
    const longCache = [{ key: "Cache-Control", value: "public, max-age=31536000, immutable" }];
    return [
      { source: "/model/:path*", headers: longCache }, // le nom du modèle contient sa version
      { source: "/ort/:path*", headers: [{ key: "Cache-Control", value: "public, max-age=604800" }] },
    ];
  },
};
module.exports = nextConfig;
