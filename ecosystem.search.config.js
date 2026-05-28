module.exports = {
  apps: [
    {
      name: 'motor-search',
      script: 'search_engine.py',
      interpreter: './venv-pipeline/bin/python',
      cwd: '/home/ubuntu/lobby-logic',
      autorestart: true,
      max_restarts: 10,
      min_uptime: '30s',
      max_memory_restart: '1500M',
      kill_timeout: 15000,
      out_file: './logs/motor-search.out.log',
      error_file: './logs/motor-search.err.log',
      merge_logs: true,
      env: {
      CORS_ORIGINS: "https://www.lobbylogic.qzz.io",
      ENV: "production",
      LD_PRELOAD: "/home/ubuntu/lobby-logic/venv-pipeline/lib/python3.10/site-packages/scikit_learn.libs/libgomp-947d5fa1.so.1.0.0"
      }
    },
  ],
};
