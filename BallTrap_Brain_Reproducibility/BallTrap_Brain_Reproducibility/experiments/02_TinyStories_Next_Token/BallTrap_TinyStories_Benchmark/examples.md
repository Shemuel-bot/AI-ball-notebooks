# Greedy text-generation examples

These are the first three held-out stories in the seeded split. The model excerpts show up to 80 tokens.

## Held-out story 1

**Opening**

sam and his dad were running in the park. sam loved running because he was very fast. his dad was not as fast, but he tried his best to

**Reference continuation excerpt**

keep up. suddenly, they saw a giant creature stomping between the trees. it was a big and strong dinosaur with thick scales on its back. it roared loudly as it moved. sam was scared, and he wanted to run away. his dad told him to be brave and that the dinosaur was just running, speeding through the forest. it was a long way away and it was in no danger of

**Decision trees alone** (emitted end token)

<unk>. he <unk> the <unk>. he was so happy and thanked. he ran to the tree and <unk> <unk>. he was very <unk> and <unk>. he was sad and <unk>, but he was scared, and she could not <unk>. he was so happy and thanked. he was very happy and thanked. the end.

**Decision trees + BallTrap** (emitted end token)

<unk>. he <unk> the <unk>. he was so happy and thanked. he ran to the tree and <unk> <unk>. he was very <unk> and <unk>. he was sad and <unk>, but he was scared, and she could not <unk>. he was so happy and thanked. he was very happy and thanked. the end.

**Frozen hash + BallTrap** (hit generation limit)

<unk>... the the. <unk>. the <unk>. <unk> <unk> <unk> <unk> <unk> <unk> <unk> <unk> <unk>. <unk> <unk> the. <unk>. <unk> <unk> there. <unk>. timmy. <unk>. <unk> <unk>.., <unk> <unk>. the <unk>...... the <unk>. and the. <unk>. to <unk> <unk>,. <unk>.,. the. <unk>.. the.. named

**Trained hash + BallTrap** (hit generation limit)

<unk>. she. the <unk> the.. the, the <unk> he <unk> and. and. <unk> <unk> the <unk> was and <unk>. he he to <unk> the <unk>.. <unk> <unk>. the <unk> <unk>. a... the. and. <unk> the. <unk> <unk>. was. <unk> <unk> the with the. to. the the outside <unk>. the. the <unk> <unk> <unk>., <unk>

**Neural MLP** (entered a loop)

<unk>. but then, he heard a <unk> and the <unk>. the <unk> was very happy. she said, " i have a <unk> to the <unk>. " lily said, " i don't know, " i will be careful. " <unk> you? " lily and said, " i will be careful. " you are you. " we can be <unk> and you are you? " lily replied.

**4-gram baseline** (entered a loop)

<unk> every day. one day, she went to the park to play. she saw a big <unk>. he was so happy and grateful to the <unk>. she was so excited to see the <unk>. she was so excited to see the <unk>.

## Held-out story 2

**Opening**

bobby was very excited to visit the farm. he was ready to see the animals and the fields. at the farm, he saw a big green field full of

**Reference continuation excerpt**

cauliflower. the cauliflower was big and white. he wanted to pick one, but his mom told him not to be careless. suddenly, a cow came and ate one of the cauliflowers. bobby laughed and giggled. he loved the way the cow ate the cauliflower so quickly. then, a goat came and started eating too! bobby was so happy that he hopped around, jumping with joy. finally, it

**Decision trees alone** (emitted end token)

<unk>. he was so happy and thanked. he was very happy and thanked. the end.

**Decision trees + BallTrap** (emitted end token)

<unk>. he was so happy and thanked. he was very happy and thanked. the end.

**Frozen hash + BallTrap** (entered a loop)

<unk>... <unk>. and <unk> <unk> a <unk> <unk>. <unk>. the. <unk> <unk>...., <unk> <unk> <unk>.. <unk>. timmy. <unk> <unk> <unk>. <unk>. <unk> <unk> <unk>. <unk> <unk> <unk>.... <unk> timmy. <unk> <unk> the and <unk> <unk>.. <unk> <unk>. <unk> the the <unk> she <unk> <unk>..... <unk>...

**Trained hash + BallTrap** (hit generation limit)

and it, the <unk>.,, to <unk> the <unk> a..... and day <unk> the,. the <unk>.. <unk> the the <unk> the <unk>, the.., <unk> <unk> <unk>. <unk> <unk> the and. her <unk>.. to <unk>,, <unk> <unk>.. <unk> a <unk>. and, the <unk> and.. she. the. and. " and.

**Neural MLP** (entered a loop)

<unk>. the <unk> was so excited and <unk> to the <unk>. he was so happy that he could go back and the <unk>. the <unk> was very happy. she said, " i have a <unk> to the <unk>. " lily said, " i don't know, " i will be careful. " <unk> you? " lily and said, " i will be careful. " you are you. "

**4-gram baseline** (entered a loop)

<unk>. he was so happy and grateful to the <unk>. she was so excited to see the <unk>. she was so excited to see the <unk>. she was so excited to see the <unk>.

## Held-out story 3

**Opening**

once upon a time, there was a little boy named timmy. timmy loved to play outside in the park. he loved to run and jump and play with his

**Reference continuation excerpt**

friends. one day, timmy saw a big red apple on the ground. he picked it up and took a big bite. it was so juicy and delicious! later that day, timmy saw his friend sarah. sarah looked upset. " what's wrong? " timmy asked. " i made a wish on a shooting star last night, " sarah said. " but it didn't come true. " timmy thought

**Decision trees alone** (emitted end token)

friends. one day, he noticed. she was so happy. he was so excited to <unk> the <unk>. he was very <unk> and <unk>. he ran around and <unk>, but he was scared, and she could not <unk>. he was so happy and thanked. he was very happy and thanked. the end.

**Decision trees + BallTrap** (emitted end token)

friends. one day, he noticed. she was so happy. he was so excited to <unk> the <unk>. he was very <unk> and <unk>. he ran around and <unk>, but he was scared, and she could not <unk>. he was so happy and thanked. he was very happy and thanked. the end.

**Frozen hash + BallTrap** (entered a loop)

<unk>.. <unk>. <unk>., <unk> <unk> <unk>... there <unk> <unk>... the <unk> the <unk> <unk>. a <unk>. <unk>.. <unk>. <unk> <unk> <unk> <unk>.. <unk> <unk> <unk>. <unk> <unk> and. <unk> <unk>. <unk> the <unk>.... the <unk>. <unk> <unk> <unk> <unk>. <unk> <unk> <unk> <unk> <unk>....... there <unk>

**Trained hash + BallTrap** (hit generation limit)

. and <unk>. " was <unk>. and... she he. <unk> and... to and and <unk>. to.. the.. the, the and the. and the and the <unk> her <unk> the <unk> <unk> <unk>. <unk>. ".., and. the in.. <unk> <unk>. <unk> the to <unk> it <unk> <unk>.. <unk>..... to

**Neural MLP** (entered a loop)

friends. one day, they went to the park with his friends. they were <unk> and they were <unk>. they <unk> and they were <unk>. they were <unk> and they were happy. they had a big <unk>. they were happy and they were happy. they had a big <unk>. they

**4-gram baseline** (entered a loop)

friends. one day, she went to the park to play. she saw a big <unk>. he was so happy and grateful to the <unk>. she was so excited to see the <unk>. she was so excited to see the <unk>.
