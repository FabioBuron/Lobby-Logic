module.exports = {
  apps: [
    {
      name: 'motor-reddit',
      script: 'reddit_monitor.py',
      interpreter: './venv/bin/python',
      // Ruta absoluta: process.env.HOME puede no resolverse bien
      // cuando PM2 arranca via systemd tras un reinicio del VPS.
      cwd: '/home/ubuntu/lobby-logic',
      autorestart: true,
      max_restarts: 10,
      min_uptime: '30s',
      max_memory_restart: '500M',
      kill_timeout: 30000,
      out_file: './logs/motor-reddit.out.log',
      error_file: './logs/motor-reddit.err.log',
      merge_logs: true,
      env: {
      CORS_ORIGINS: "https://www.lobbylogic.qzz.io",
      ENV: "production",
      }
    },
  ],
};
