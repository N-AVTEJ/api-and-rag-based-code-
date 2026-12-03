# import random

# num = random.randint(1,10)

# tries = 0

# guess = int(input("guess the number  from 1 to 10: "))

# if num == guess:
#   tries += 1
#   print("your guess is correct and you took", tries, "tries")

# elif num > guess:
#   tries += 1
#   print("your guess is low")
# elif num < guess:
#   tries += 1
#   print("your guess is high")
# else:
#   print("you guess is wrong")

def sum(a, b):
  sum = int(input("enter the first number: "))
  sum = int(input("enter the second number: "))
  print("the sum is", a + b)

sum(5, 10)