import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // gzip in the rewrite proxy buffers the SSE stream until it ends.
  compress: false,
  async rewrites() {
    const backend = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
    return [
      {
        source: "/api/:path*",
        destination: `${backend}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
