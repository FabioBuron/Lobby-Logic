module.exports = {
  apps: [
    {
      name: 'motor-steam',
      script: 'steam_monitor.py',
      interpreter: './venv/bin/python',
      cwd: '/home/ubuntu/lobby-logic',
      autorestart: true,
      max_restarts: 10,
      min_uptime: '30s',
      max_memory_restart: '500M',
      kill_timeout: 30000,
      out_file: './logs/motor-steam.out.log',
      error_file: './logs/motor-steam.err.log',
      merge_logs: true,
      env: {
      CORS_ORIGINS: "https://www.lobbylogic.qzz.io",
      ENV: "production",
      }
    },
  ],
};
