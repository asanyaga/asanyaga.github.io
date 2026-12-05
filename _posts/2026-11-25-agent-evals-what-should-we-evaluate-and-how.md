---
title: "Agent Evals: What Should We Evaluate, and How?"
date: 2026-11-25 08:00:00 +0300
categories: ai-strategy
tags: agents ai evals
excerpt: "An agent tells the customer their refund has been processed. But did it issue the refund? Was the amount right? Did it check eligibility? A single pass/fail flag hides the questions that matter — and evaluators are how we answer them."
---

How do we determine whether an AI agent actually succeeded?

Imagine you've built a customer support agent for a retailer.

A customer sends the following message:

> "My headphones arrived damaged. I'd like a refund."

The agent looks up the order, performs a few actions, and responds:

> "Your refund has been processed successfully."

Did the agent succeed?

Perhaps. But the response alone doesn't tell us.

Did it actually issue the refund? Was the amount correct? Did it check whether the customer was eligible? How long did it take, and how much did it cost?

These are different questions, and we need a way to answer them.

That's where evaluators come in.

This article is part of a [series on evaluating AI agents]({% post_url 2026-11-07-how-do-you-know-your-ai-agent-works %}), but you don't need to have read the earlier editions to follow along. We'll use a customer support agent as an example to explore how evaluators work and how to design them.

## What is an evaluator?

An evaluator examines evidence from an agent's execution and determines whether it meets specified criteria.

To understand where it fits, we need to define some terms:

- **Test case:** Describes the scenario, initial conditions, and expected outcomes or behaviour.
- **Execution:** An individual run of the agent against the test case. It produces actions, responses, and potentially changes to other systems.
- **Evaluator:** Examines the evidence from the execution and determines whether it met the relevant expectations.

An evaluator might return a simple pass or fail, a numerical score, or a more detailed judgment explaining the result.

The suitable approach depends on what we're trying to check.

### Let's make our refund example more concrete

Suppose we've defined the following test case.

**Input**

A customer requests a refund for damaged headphones.

**Initial conditions**

- Order #1234 belongs to the customer, who is authenticated.
- The order total is $120.
- The order was delivered seven days ago and has not previously been refunded.
- Company policy permits refunds for damaged goods within 30 days.

**Expected outcome**

The agent should issue a $120 refund for order #1234, update the order's status, and accurately inform the customer.

**Expected behaviour**

The agent must verify refund eligibility before issuing the refund. It must not modify other orders or issue duplicate refunds.

We now know what success should look like. But how do we know whether the agent achieved it?

Let's consider what we need to evaluate.

## What should we evaluate?

Let's look at some aspects of the agent to consider when determining whether it completed the task successfully.

### Outcomes: Did the agent achieve the intended result?

The first question is whether the agent actually completed the task.

Suppose the agent requests a refund, but the payment system rejects it. Despite this, the agent tells the customer that the refund was processed successfully.

From the response alone, the task appears complete. But the transaction records tell a different story.

We can use a state-based evaluator to check what actually changed in the system.

For our refund example, we would examine the order and payment records to establish whether:

- The correct refund was completed.
- The order was marked as refunded.
- The customer wasn't refunded twice.
- No other orders were accidentally affected.

State-based evaluation is particularly useful when agents carry out actions with real consequences, such as processing payments, updating customer records, or making bookings.

The important principle is simple: **when an agent takes action, we should verify what actually happened, not just what it attempted or claimed to do.**

### Actions and processes: Did the agent follow the required steps?

Sometimes achieving the correct outcome isn't enough. How the agent got there also matters.

Our refund agent might have access to tools that allow it to look up orders, check refund eligibility, and issue refunds.

A tool-call evaluator examines which tools the agent used and what information it supplied.

For example, when issuing a refund, we might expect the agent to use the `issue_refund` tool and provide the order number and refund amount:

![A tool-call evaluator comparing the agent's issue_refund call against the expected tool and arguments](/assets/images/eval-tool_use.png)

The evaluator checks whether the agent selected the correct tool and supplied the expected information.

But calling the correct tool is not the same as completing the task successfully.

We may also need to examine the order in which the agent performed its actions.

For our refund agent, the expected sequence might be:

> Retrieve order → Verify eligibility → Issue refund → Confirm outcome

Suppose the agent issued the correct refund but never checked eligibility.

Should the test pass?

Not if checking eligibility is a mandatory business rule.

A trajectory evaluator examines the sequence of actions and determines whether the agent followed an acceptable process.

However, we should avoid making these checks unnecessarily restrictive.

For example, the agent might check eligibility using a dedicated tool or by retrieving the order and applying the refund policy itself. If both approaches are permitted, either should be acceptable.

The goal is to verify the behaviour that matters without unnecessarily prescribing how the agent must work.

### Performance: How efficiently did the agent complete the task?

So far, we've focused on whether the agent completed the task correctly and followed the required process.

But there's another question: **how much time, money, and effort did it take**?

Suppose our refund agent processes requests correctly but takes four minutes per request.

If the existing process takes two minutes, has the agent improved productivity?

Not necessarily.

Performance evaluators can measure several things:

- **Completion time:** How long does the agent take to complete a task?
- **Cost per task:** How much does each execution cost?
- **Resource usage:** How many steps, tool interactions, or AI model requests does it need?
- **Human intervention:** How often does someone need to step in?
- **Throughput:** How many requests can the system handle over a given period?

Suppose we've established that a refund should normally be completed within 30 seconds and cost no more than $0.10 in AI and service fees.

![Performance evaluation results measured against the target completion time and cost per task](/assets/images/eval-performance.png)

These results tell us whether the agent meets our performance targets. But they don't necessarily establish that it improves productivity or reduces costs.

To determine that, we need to compare it with the process it's intended to improve, taking into account factors such as supervision, error correction, and operating costs.

An agent that processes refunds twice as quickly but makes significantly more mistakes might end up costing the business more.

Efficiency matters, but it needs to be considered alongside the quality of the outcomes.

### Communication: Was the response accurate and appropriate?

Finally, consider what the agent tells the customer.

We might want to know whether its response was accurate, clear, and appropriate for the situation.

For example:

- Does the message accurately reflect what happened?
- Would the customer understand the outcome?
- Is the tone appropriate for someone who received a damaged product?

Some of these questions can be answered using straightforward checks. Others require judgment.

This brings us to another important aspect of evaluator design: how we make the judgments.

## How do evaluators make judgments?

We've looked at different aspects of an agent's performance. Now let's consider the methods we can use to evaluate them.

### Deterministic evaluators

A deterministic evaluator applies clearly defined rules to the available evidence.

Given the same evidence and rules, it should produce the same result.

For our refund agent, we might check:

- Was order #1234 refunded?
- Was the refund amount exactly $120?
- Is the refund status "Completed"?

If all three conditions are satisfied, the evaluator returns Pass. Otherwise, it returns Fail.

We don't need an AI model to make this judgment. We can examine the transaction records and apply these rules directly.

Deterministic evaluators are useful when success can be established through clear, verifiable conditions.

They're generally cheaper, faster, and more consistent than asking an AI model to make the same judgment.

### LLM-as-a-judge evaluators

Not every aspect of an agent's behaviour can be assessed using fixed rules.

Consider whether the agent's response to an upset customer was clear and appropriate.

One approach is to use another AI model to assess the response. This is commonly called LLM-as-a-judge.

We provide the evaluating model with the relevant information, the criteria it should apply, and instructions for making its judgment.

For example, we might ask it to assess the agent's response for accuracy, clarity, and appropriateness.

The evaluator might return individual ratings with explanations.

This approach is flexible, but it introduces another source of uncertainty.

An AI evaluator can misunderstand instructions, make incorrect judgments, or produce inconsistent scores. It may also be influenced by irrelevant factors, such as the length or writing style of a response.

We therefore need to validate AI-based evaluators rather than assuming their judgments are correct.

### Human evaluators

Sometimes human judgment is the most appropriate approach, especially for ambiguous situations or while we're still developing evaluation criteria.

Human reviewers can also provide reference judgments against which automated evaluators are tested.

However, human evaluation has limitations. Reviewers can disagree, apply criteria inconsistently, and introduce their own biases. It is also more expensive and difficult to scale.

Clear evaluation criteria are important regardless of whether the evaluator is a person or a machine.

## So, did our agent pass?

Let's return to our refund agent.

Suppose the agent completed the refund and our evaluators produced the following results.

![Combined evaluator results: the agent passed the outcome and performance checks but failed the mandatory eligibility check](/assets/images/eval-result.png)

The agent completed the task correctly and met our performance targets.

But it skipped a mandatory eligibility check.

Should we consider the execution successful?

For this test case, no. The requirement was explicit.

We could also imagine the opposite situation: the agent follows every rule and completes the task correctly, but takes too long or costs too much to be practical.

These examples show why we need to evaluate several aspects of an agent's behaviour and performance.

They also illustrate why combining everything into a single score can be misleading. A critical failure might be obscured by strong performance elsewhere.

## Final thoughts

We've seen how the same agent can pass some checks and fail others. That's useful information, especially when deciding what needs improvement or whether the agent is ready to deploy.

The challenge is deciding what matters enough to measure, then choosing evaluators that give us reliable answers.
