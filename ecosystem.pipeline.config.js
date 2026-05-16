module.exports = {
  apps: [
    {
      name: 'motor-pipeline',
      script: 'pipeline.py',
      interpreter: './venv/bin/python',
      cwd: '/home/ubuntu/lobby-logic',
      autorestart: true,
      max_restarts: 10,
      min_uptime: '60s',
      max_memory_restart: '8000M',
      kill_timeout: 60000,
      out_file: './logs/motor-pipeline.out.log',
      error_file: './logs/motor-pipeline.err.log',
      merge_logs: true,
      env: {
      CORS_ORIGINS: "https://www.lobbylogic.qzz.io",
      ENV: "production",
      }
    },
  ],
};
