# Lebrel provider installed

Run `hermes model`, choose **Lebrel** and paste your API key, or set it yourself:

```bash
echo 'LEBREL_API_KEY=<your-api-key>' >> ~/.hermes/.env
hermes --provider lebrel --model lebrel/deepseek-v4.1-flash-uncensored
```

Create a key at <https://lebrel.ai/dashboard#keys>. Docs: <https://lebrel.ai/docs>.
