module.exports = {
  apps: [
    {
      name: 'motor-pipeline',
      script: 'pipeline.py',
      interpreter: './venv-pipeline/bin/python',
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
        CORS_ORIGINS: 'https://www.lobbylogic.qzz.io',
        ENV: 'production',
        LD_PRELOAD: '/home/ubuntu/lobby-logic/venv-pipeline/lib/python3.10/site-packages/scikit_learn.libs/libgomp-947d5fa1.so.1.0.0',
        PYTHONUNBUFFERED: '1',
        MMBERT_PATH: '/home/ubuntu/lobby-logic/models/mmbert-2',
      }
    },
  ],
};
