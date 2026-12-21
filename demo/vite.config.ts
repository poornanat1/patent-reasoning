import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Relative base and hash routes, so the build runs from any path (GitHub Pages included).
export default defineConfig({ base: "./", plugins: [react()] });
