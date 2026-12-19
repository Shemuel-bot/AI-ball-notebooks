"""Hand-written diverse instruction->complete-response pairs, no next-token targets."""
from dataclasses import dataclass
@dataclass
class Pair:
    category:str
    input:str
    target:str
    split:str

pairs=[
# Social conversation
('social', 'hello!', 'hello! how can i help?', 'train'),
('social', 'good morning', 'good morning! i hope you have a good day.', 'train'),
('social', 'thank you for your help', "you're welcome!", 'train'),
('social', 'how are you today?', "i'm doing well. how can i help?", 'train'),
('social', 'hi there', 'hello! how can i help?', 'test_para'),
('social', 'thanks a lot', "you're welcome!", 'test_para'),
('social', 'good evening', 'good evening! how can i help?', 'test_novel'),
# Factual knowledge
('facts', 'what is the capital of france?', 'paris is the capital of france.', 'train'),
('facts', 'which planet is the red planet?', 'mars is known as the red planet.', 'train'),
('facts', 'what do bees make?', 'bees make honey.', 'train'),
('facts', 'what is the largest ocean?', 'the pacific ocean is the largest ocean.', 'train'),
('facts', 'name the capital of france', 'paris is the capital of france.', 'test_para'),
('facts', 'which ocean is the biggest?', 'the pacific ocean is the largest ocean.', 'test_para'),
('facts', 'what is the capital of japan?', 'tokyo is the capital of japan.', 'test_novel'),
# Math
('math', 'what is two plus three?', 'two plus three is five.', 'train'),
('math', 'what is four plus one?', 'four plus one is five.', 'train'),
('math', 'calculate six minus two', 'six minus two is four.', 'train'),
('math', 'what is three times two?', 'three times two is six.', 'train'),
('math', 'add two and three', 'two plus three is five.', 'test_para'),
('math', 'what is one plus four?', 'one plus four is five.', 'test_novel'),
('math', 'calculate seven minus three', 'seven minus three is four.', 'test_novel'),
# Simple language reasoning / commonsense
('commonsense', 'why do people wear coats in winter?', 'coats help people stay warm in cold weather.', 'train'),
('commonsense', 'why should we drink water?', 'water helps the body stay hydrated.', 'train'),
('commonsense', 'why does ice melt in the sun?', 'heat from sunlight causes ice to melt.', 'train'),
('commonsense', 'what should i do if i feel tired?', 'rest and get enough sleep.', 'train'),
('commonsense', 'why are jackets useful when it is cold?', 'jackets help people stay warm in cold weather.', 'test_para'),
('commonsense', 'why does snow melt when it gets warm?', 'heat causes snow to melt.', 'test_novel'),
# Science explanation
('science', 'explain gravity in one sentence', 'gravity is the attraction between masses.', 'train'),
('science', 'what is photosynthesis?', 'plants use sunlight to make chemical energy.', 'train'),
('science', 'why is the sky blue?', 'air scatters blue light more strongly.', 'train'),
('science', 'what is an atom?', 'an atom is a basic unit of ordinary matter.', 'train'),
('science', 'define gravity briefly', 'gravity is the attraction between masses.', 'test_para'),
('science', 'what causes a rainbow?', 'light bends and separates inside water droplets.', 'test_novel'),
# Word tasks
('language', 'what is the opposite of hot?', 'the opposite of hot is cold.', 'train'),
('language', 'what is the opposite of tall?', 'the opposite of tall is short.', 'train'),
('language', 'translate cat to spanish', 'cat in spanish is gato.', 'train'),
('language', 'translate dog to spanish', 'dog in spanish is perro.', 'train'),
('language', 'give an antonym for hot', 'the opposite of hot is cold.', 'test_para'),
('language', 'translate bird to spanish', 'bird in spanish is pajaro.', 'test_novel'),
# Practical advice
('advice', 'how can i remember a new word?', 'review it often and use it in a sentence.', 'train'),
('advice', 'how should i start a study session?', 'choose one goal and remove distractions.', 'train'),
('advice', 'how can i save time cooking?', 'prepare ingredients before you start.', 'train'),
('advice', 'how can i be a better listener?', 'pay attention and ask thoughtful questions.', 'train'),
('advice', 'what is a way to learn vocabulary?', 'review words often and use them in sentences.', 'test_para'),
('advice', 'how do i organize my desk?', 'remove clutter and group similar items.', 'test_novel'),
# Creative writing
('creative', 'write a short line about the moon', 'the moon shines over a quiet field.', 'train'),
('creative', 'write a short line about rain', 'soft rain taps on the window.', 'train'),
('creative', 'write a short line about the sea', 'the sea whispers against the shore.', 'train'),
('creative', 'write a short line about trees', 'tall trees sway in the evening wind.', 'train'),
('creative', 'write one poetic sentence about rain', 'soft rain taps on the window.', 'test_para'),
('creative', 'write a short line about stars', 'bright stars glitter in the night sky.', 'test_novel'),
]
DATA=[Pair(*p) for p in pairs]
if __name__=='__main__':
 from collections import Counter
 print(len(DATA),Counter(p.split for p in DATA),Counter(p.category for p in DATA))
