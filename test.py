
import datetime as dt

now = dt.datetime.now()
minute_rounded = (now.minute + 5) // 10 * 10
now_rounded = now.replace(minute=(now.minute // 10) * 10)
train_dir = f"{now_rounded:%Y-%m-%d}/{now_rounded:%H-%M}"
train_dir = f"{now:%Y-%m-%d}/{now:%H}-{minute_rounded:02d}"

print(train_dir)
