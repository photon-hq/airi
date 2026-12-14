import type { Sql } from 'postgres'

import { readFileSync } from 'node:fs'
import { env } from 'node:process'
import { setTimeout as sleep } from 'node:timers/promises'

import postgres from 'postgres'

import { eq, inArray } from 'drizzle-orm'
import { drizzle } from 'drizzle-orm/postgres-js'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'

import { mockDB } from '../../libs/mock-db'
import { ApiError } from '../../utils/error'
import { nanoid } from '../../utils/id'
import { createChatService } from '../chats'

import * as schema from '../../schemas'

const messageConflict = {
  statusCode: 409,
  errorCode: 'CONFLICT',
  message: 'Message already belongs to another chat',
}

describe('chatService', () => {
  let db: any
  let service: ReturnType<typeof createChatService>

  beforeAll(async () => {
    db = await mockDB(schema)
    service = createChatService(db)
  })

  it('syncChat should create chat, members and messages on first sync', async () => {
    const result = await service.syncChat('user-1', {
      chat: { id: 'chat-1', type: 'private', title: 'First' },
      members: [{ type: 'character', characterId: 'char-1' }],
      messages: [
        { id: 'msg-1', role: 'user', content: 'hello' },
        { id: 'msg-2', role: 'assistant', content: 'hi' },
      ],
    })
    expect(result).toEqual({ chatId: 'chat-1' })

    const chat = await db.query.chats.findFirst({ where: eq(schema.chats.id, 'chat-1') })
    expect(chat).toMatchObject({ type: 'private', title: 'First' })

    const members = await db.select().from(schema.chatMembers).where(eq(schema.chatMembers.chatId, 'chat-1'))
    expect(members.map((m: any) => [m.memberType, m.userId, m.characterId])).toEqual(expect.arrayContaining([
      ['user', 'user-1', null],
      ['character', null, 'char-1'],
    ]))
    expect(members).toHaveLength(2)

    const messages = await db.select().from(schema.messages).where(eq(schema.messages.chatId, 'chat-1')).orderBy(schema.messages.id)
    expect(messages.map((m: any) => [m.id, m.senderId, m.role, m.content])).toEqual([
      ['msg-1', 'user-1', 'user', 'hello'],
      ['msg-2', 'char-1', 'assistant', 'hi'],
    ])
  })

  it('syncChat should update sender, role, content and updatedAt of its own messages on re-sync', async () => {
    const stale = new Date('2020-01-01T00:00:00Z')
    await db.update(schema.messages).set({ updatedAt: stale }).where(eq(schema.messages.id, 'msg-1'))
    const [before] = await db.select().from(schema.messages).where(eq(schema.messages.id, 'msg-1'))

    await service.syncChat('user-1', {
      chat: { id: 'chat-1' },
      members: [{ type: 'character', characterId: 'char-1' }],
      messages: [{ id: 'msg-1', role: 'assistant', content: 'edited' }],
    })

    const [after] = await db.select().from(schema.messages).where(eq(schema.messages.id, 'msg-1'))
    expect(after).toMatchObject({ chatId: 'chat-1', senderId: 'char-1', role: 'assistant', content: 'edited' })
    expect(after.createdAt).toEqual(before.createdAt)
    expect(after.updatedAt.getTime()).toBeGreaterThan(stale.getTime())
  })

  it('syncChat should reject a message that belongs to another chat with 409', async () => {
    await expect(service.syncChat('user-1', {
      chat: { id: 'chat-2' },
      messages: [{ id: 'msg-2', role: 'user', content: 'stolen' }],
    })).rejects.toMatchObject(messageConflict)

    const [message] = await db.select().from(schema.messages).where(eq(schema.messages.id, 'msg-2'))
    expect(message).toMatchObject({ chatId: 'chat-1', senderId: 'char-1', role: 'assistant', content: 'hi' })
    expect(await db.query.chats.findFirst({ where: eq(schema.chats.id, 'chat-2') })).toBeUndefined()
    expect(await db.select().from(schema.chatMembers).where(eq(schema.chatMembers.chatId, 'chat-2'))).toEqual([])
  })

  it('syncChat should roll back the whole sync when any message belongs to another chat', async () => {
    await service.syncChat('user-1', {
      chat: { id: 'chat-other' },
      messages: [{ id: 'foreign', role: 'user', content: 'theirs' }],
    })
    const [ownBefore] = await db.select().from(schema.messages).where(eq(schema.messages.id, 'msg-1'))

    await expect(service.syncChat('user-1', {
      chat: { id: 'chat-1', title: 'Renamed' },
      members: [{ type: 'character', characterId: 'char-2' }],
      messages: [
        { id: 'msg-1', role: 'user', content: 'own edit' },
        { id: 'msg-3', role: 'user', content: 'new' },
        { id: 'foreign', role: 'user', content: 'stolen' },
      ],
    })).rejects.toMatchObject(messageConflict)

    const chat = await db.query.chats.findFirst({ where: eq(schema.chats.id, 'chat-1') })
    expect(chat?.title).toBe('First')
    const members = await db.select().from(schema.chatMembers).where(eq(schema.chatMembers.chatId, 'chat-1'))
    expect(members).toHaveLength(2)
    const [ownAfter] = await db.select().from(schema.messages).where(eq(schema.messages.id, 'msg-1'))
    expect(ownAfter).toEqual(ownBefore)
    expect(await db.select().from(schema.messages).where(eq(schema.messages.id, 'msg-3'))).toEqual([])
    const [foreign] = await db.select().from(schema.messages).where(eq(schema.messages.id, 'foreign'))
    expect(foreign).toMatchObject({ chatId: 'chat-other', content: 'theirs' })
  })

  it('syncChat should reject a message that another chat claims after the ownership check', async () => {
    // NOTICE: mockDB is PGlite with a single connection, so two transactions cannot interleave here.
    // The proxies below make another chat's message appear on the same transaction right after the
    // ownership SELECT resolves, which is what a concurrent sync does on a real server.
    let claimed = false
    let attemptedWriteAfterClaim = false
    const claimAfterOwnershipCheck = (tx: any) => new Proxy(tx, {
      get(target, prop) {
        if (prop === 'insert') {
          return (table: any) => {
            if (table === schema.messages)
              attemptedWriteAfterClaim = claimed
            return target.insert(table)
          }
        }
        if (prop !== 'select')
          return Reflect.get(target, prop)

        return (...args: any[]) => ({
          from: (table: any) => {
            const query = target.select(...args).from(table)
            if (table !== schema.messages || args[0]?.chatId !== schema.messages.chatId)
              return query

            const then = query.then.bind(query)
            query.then = (resolve: any, reject: any) => then(async (rows: any) => {
              expect(rows).toEqual([])
              await target.insert(schema.chats).values({ id: 'late-owner', type: 'private' })
              await target.insert(schema.messages).values({
                id: 'late',
                chatId: 'late-owner',
                senderId: 'user-2',
                role: 'user',
                content: 'theirs',
                mediaIds: [],
                stickerIds: [],
              })
              claimed = true
              return rows
            }).then(resolve, reject)
            return query
          },
        })
      },
    })
    const racedService = createChatService(new Proxy(db, {
      get(target, prop) {
        if (prop !== 'transaction')
          return Reflect.get(target, prop)
        return (callback: (tx: any) => Promise<unknown>) => target.transaction((tx: any) => callback(claimAfterOwnershipCheck(tx)))
      },
    }))

    await expect(racedService.syncChat('user-1', {
      chat: { id: 'chat-4' },
      messages: [
        { id: 'msg-4', role: 'user', content: 'new' },
        { id: 'late', role: 'user', content: 'stolen' },
      ],
    })).rejects.toMatchObject(messageConflict)

    expect(claimed).toBe(true)
    expect(attemptedWriteAfterClaim).toBe(true)
    expect(await db.query.chats.findFirst({ where: eq(schema.chats.id, 'late-owner') })).toBeUndefined()
    expect(await db.query.chats.findFirst({ where: eq(schema.chats.id, 'chat-4') })).toBeUndefined()
    expect(await db.select().from(schema.chatMembers).where(eq(schema.chatMembers.chatId, 'chat-4'))).toEqual([])
    expect(await db.select().from(schema.messages).where(inArray(schema.messages.id, ['msg-4', 'late']))).toEqual([])
  })
})

const postgresUrl = env.AIRI_TEST_POSTGRES_URL

function doesHavePostgres() {
  if (!postgresUrl)
    console.warn('Skipping chatService PostgreSQL concurrency tests, because AIRI_TEST_POSTGRES_URL is not set')

  return !!postgresUrl
}

/**
 * Concurrency tests against a real PostgreSQL server.
 *
 * Each run creates a throwaway database on the server behind `AIRI_TEST_POSTGRES_URL`
 * (the role needs CREATEDB), applies the committed migration and drops the database afterwards.
 */
describe.skipIf(!doesHavePostgres())('chatService on PostgreSQL (AIRI_TEST_POSTGRES_URL)', { timeout: 30_000 }, () => {
  const database = `airi_test_chats_${nanoid().toLowerCase().replace(/[^a-z0-9]/g, '')}`
  let admin: Sql
  let client: Sql
  let created = false
  let service: ReturnType<typeof createChatService>

  /**
   * Waits until `count` sessions are queued on a lock of the `messages` table.
   */
  async function waitForBlockedOnMessages(count: number) {
    for (let i = 0; i < 500; i++) {
      const [{ blocked }] = await client`
        select count(distinct pid)::int as blocked from pg_locks
        where not granted and relation = 'messages'::regclass and mode = 'RowExclusiveLock'
          and database = (select oid from pg_database where datname = current_database())
      `
      if (blocked === count)
        return
      await sleep(10)
    }
    throw new Error(`expected ${count} sessions blocked on messages`)
  }

  /**
   * Starts both calls while a third session holds `messages` in SHARE mode, so both
   * transactions reach their first write to `messages` before either may proceed.
   */
  async function race<A, B>(a: () => Promise<A>, b: () => Promise<B>) {
    let settled!: Promise<[PromiseSettledResult<A>, PromiseSettledResult<B>]>
    await client.begin(async (gate) => {
      await gate.unsafe('lock table messages in share mode')
      settled = Promise.allSettled([a(), b()])
      await waitForBlockedOnMessages(2)
    })
    return await settled
  }

  beforeAll(async () => {
    admin = postgres(postgresUrl!, { max: 1, onnotice: () => {} })
    await admin.unsafe(`create database "${database}"`)
    created = true

    // NOTICE: ?database= overrides the database option via startup parameters
    // (`postgres/src/index.js:484-488`, `postgres/src/connection.js:998-1004`).
    const testUrl = new URL(postgresUrl!)
    testUrl.searchParams.delete('database')
    client = postgres(testUrl.href, { database, max: 4, onnotice: () => {} })
    const [{ name }] = await client`select current_database() as name`
    expect(name).toBe(database)
    await client.unsafe(readFileSync(new URL('../../../drizzle/0000_mean_slipstream.sql', import.meta.url), 'utf8'))
    service = createChatService(drizzle(client, { schema }) as any)
  })

  afterAll(async () => {
    try {
      await client?.end({ timeout: 5 })
      if (created)
        await admin.unsafe(`drop database if exists "${database}" with (force)`)
    }
    finally {
      await admin?.end({ timeout: 5 })
    }
  })

  it('syncChat should let only one of two chats claim the same new message id at once', async () => {
    const sync = (chatId: string) => service.syncChat('user-1', {
      chat: { id: chatId },
      messages: [{ id: 'shared', role: 'user', content: `body-${chatId}` }],
    })

    const results = await race(() => sync('chat-a'), () => sync('chat-b'))
    const [stored] = await client`select chat_id, content from messages where id = 'shared'`

    const fulfilled = results.filter(r => r.status === 'fulfilled')
    const rejected = results.filter(r => r.status === 'rejected')
    expect(results.map(r => r.status).sort(), `stored row ${JSON.stringify(stored)}`).toEqual(['fulfilled', 'rejected'])
    expect((rejected[0] as PromiseRejectedResult).reason).toBeInstanceOf(ApiError)
    expect((rejected[0] as PromiseRejectedResult).reason).toMatchObject(messageConflict)

    const winner = (fulfilled[0] as PromiseFulfilledResult<{ chatId: string }>).value.chatId
    const loser = winner === 'chat-a' ? 'chat-b' : 'chat-a'
    expect(stored).toEqual({ chat_id: winner, content: `body-${winner}` })
    expect(await client`select id from chats where id = ${loser}`).toHaveLength(0)
    expect(await client`select id from chat_members where chat_id = ${loser}`).toHaveLength(0)
  })
})
