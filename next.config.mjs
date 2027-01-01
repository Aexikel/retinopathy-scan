/** @type {import('next').NextConfig} */
const nextConfig = {
  reactCompiler: true,
  // Returning visitors load the model from cache. The files are cached for a
  // year, so a new model needs a new folder name (model-v3, ...).
  async headers() {
    return [
      {
        source: "/model-v2/:file*",
        headers: [{ key: "Cache-Control", value: "public, max-age=31536000, immutable" }],
      },
    ];
  },
};

export default nextConfig;
