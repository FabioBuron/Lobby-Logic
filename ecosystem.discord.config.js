module.exports = {
  apps: [
    {
      name: 'motor-discord',
      script: 'discord_monitor.py',
      interpreter: './venv/bin/python',
      cwd: '/home/ubuntu/lobby-logic',
      autorestart: true,
      max_restarts: 10,
      min_uptime: '30s',
      max_memory_restart: '500M',
      kill_timeout: 15000,
      out_file: './logs/motor-discord.out.log',
      error_file: './logs/motor-discord.err.log',
      merge_logs: true,
      env: {
      CORS_ORIGINS: "https://www.lobbylogic.qzz.io",
      ENV: "production",
      }
    },
  ],
};
