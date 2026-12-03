"""Check the frontend's root .dockerignore with Docker's actual context matcher."""
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = {
    "README.md", "frontend/package.json", "frontend/pnpm-lock.yaml",
    "frontend/pnpm-workspace.yaml", "frontend/patches/dependency.patch",
    "frontend/app/package.json", "frontend/app/src/page.tsx",
    "frontend/app/public/logo.svg", "frontend/packages/widget-react/package.json",
    "frontend/packages/widget-react/src/index.ts",
}
EXCLUDED = {
    ".env", ".env.production", ".git/config", ".github/workflows/example.yml",
    "backend/source.py", "data/document.txt", "redis-data/dump.rdb",
    "frontend/app/.env", "frontend/app/.env.local", "frontend/app/.env.production",
    "frontend/.npmrc", "frontend/app/.git/config", "frontend/app/certificates/private.pem",
    "frontend/app/.vercel/project.json", "frontend/app/.next/server/output.js",
    "frontend/node_modules/example/index.js", "frontend/packages/widget-react/dist/widget.js",
}


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        context = Path(temporary) / "context"
        output = Path(temporary) / "output"
        for name in REQUIRED | EXCLUDED:
            path = context / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test fixture")
        shutil.copyfile(ROOT / ".dockerignore", context / ".dockerignore")
        subprocess.run(
            ["docker", "buildx", "build", "--file", "-", "--network", "none",
             "--output", f"type=local,dest={output}", str(context)],
            input="FROM scratch\nCOPY . /\n", text=True, check=True,
        )
        included = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
        if included != REQUIRED:
            raise RuntimeError(f"Missing build inputs: {sorted(REQUIRED - included)}. "
                               f"Unexpected build inputs: {sorted(included - REQUIRED)}.")


if __name__ == "__main__":
    main()
