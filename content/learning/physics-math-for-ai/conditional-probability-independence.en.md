## Conditioning changes the denominator

Your phone has flagged a message as spam. How much should you trust that flag? You open ten messages and find two real spam messages. The filter flagged three messages. Just one of those three is spam.

**Pick a message from the flagged pile.** Leave the three flags on the table. One belongs to a spam message, so your chance is one in three, or $\tfrac13$. The bottom number counts the messages you could pick. The top number counts the ones you were looking for in that pile. This fraction of correct flags is called **precision**.

**How much of the spam did the filter catch?** Start with the two real spam messages. One has a flag, so the filter caught $\tfrac12$ of them. This fraction is called **recall**. The same message counts as a success both times. What changed was the pile you started with.

Here is a shorthand. Let $A$ mean spam and $B$ mean flagged. Read $P(A\mid B)$ as “the chance of spam given a flag.” The right side of the bar names the pile to keep. The symbol $A\cap B$ means a message has both properties. Picking uniformly from these ten messages gives

$$
P(A\mid B)=\frac{P(A\cap B)}{P(B)}
=\frac{1/10}{3/10}=\frac13,\qquad P(B)>0.
$$

## Reverse the conditional with Bayes

For $P(B\mid A)$, the denominator contains the two A outcomes, giving one half. Express the same joint probability in the two possible conditioning orders to obtain Bayes’ rule. Here $\frac{(1/2)(1/5)}{3/10}=\frac13$. The denominator $P(B)$ can also be obtained by summing the A and non-A alternatives. The small table exposes the role of the prior population proportion.

$$
P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)},\quad P(B)=P(B\mid A)P(A)+P(B\mid A^c)P(A^c).
$$

## Independence is not disjointness

Try a different inbox. Three of its nine messages are spam. Inspect only the three flagged messages and one is spam. Picking from the whole inbox gives $\tfrac39$; picking from the flagged pile gives $\tfrac13$. Seeing a flag leaves the chance of spam unchanged. In this inbox the two events are **independent**.

Sort the nine messages into four piles: both spam and flagged, spam only, flagged only, and neither. The counts are $(1,2,2,4)$. The chance of both marks is $\tfrac19=\tfrac13\times\tfrac13$. Imagine instead that the two marks could never appear together. Seeing a flag would immediately lower the chance of spam to zero. Events that cannot overlap are called **disjoint**.

$$
A\perp B\iff P(A\cap B)=P(A)P(B).
$$

## When the denominator vanishes

If B has zero count, the elementary ratio cannot define $P(A\mid B)$; the interface shows an undefined value rather than inventing zero. If every count is zero, even the probability distribution is undefined. Independence involving null events still makes sense through the product condition. Regular conditional laws for continuous variables require a separate construction. In selection effects or classifier evaluation, identify the observed population before interpreting a conditional.

**Check a new case.** Add one legitimate message that the filter flags. There are still two actual spam messages. Four messages are now flagged, so precision falls to $1/4$. Recall stays at $1/2$. Which denominator changed when the new observation arrived?

## Moving the filter to another inbox

Test the same filter on two inboxes. The first has 20 spam messages and 80 legitimate messages. Suppose it flags half the spam and a quarter of the legitimate mail. The flagged pile holds 10 spam and 20 legitimate messages, giving precision $\tfrac{10}{30}=\tfrac13$. The second inbox has 60 spam and 40 legitimate messages. At the same flagging rates, its pile holds 30 spam and 10 legitimate messages, giving precision $\tfrac{30}{40}=\tfrac34$. What is recall in each inbox? It is $\tfrac12$ in both. This is why a classifier evaluation should report how common spam was in the test data.

## Exercises with explanations

1. What is the default $P(A)$? **Two out of ten, or 0.2.**
2. Can a null B be independent of A? **Yes: the product condition holds.**
3. Does independence always make the conditional ratio available? **No: its denominator must be positive.**

Further reading: [Pishro-Nik, Introduction to Probability, Statistics, and Random Processes](https://www.probabilitycourse.com/).
