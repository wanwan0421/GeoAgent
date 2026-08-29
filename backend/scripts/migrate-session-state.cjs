const crypto = require('crypto');
const mongoose = require('mongoose');
require('dotenv').config();

const apply = process.argv.includes('--apply');

function legacySlotId(entry, index) {
  const explicit = entry?.slotId || entry?.slot_id || entry?.slotKey || entry?.slot_key;
  if (explicit) return String(explicit);
  const seed = JSON.stringify({ index, file: entry?.fileId || entry?.file_id || entry?.filePath || entry?.file_path || '' });
  return `legacy-${crypto.createHash('sha256').update(seed).digest('hex').slice(0, 24)}`;
}

function profilesBySlot(profile) {
  const entries = Array.isArray(profile)
    ? profile
    : Array.isArray(profile?.data_profiles)
      ? profile.data_profiles
      : profile && typeof profile === 'object'
        ? [profile]
        : [];
  return Object.fromEntries(entries.map((entry, index) => [
    legacySlotId(entry, index),
    entry?.profile && typeof entry.profile === 'object' ? entry : { profile: entry },
  ]));
}

async function main() {
  const uri = process.env.mongodbUrl || process.env.MONGODB_URL;
  if (!uri) throw new Error('mongodbUrl or MONGODB_URL is required');
  const connection = await mongoose.createConnection(uri).asPromise();
  const sessions = connection.collection('sessions');
  const cursor = sessions.find({
    $or: [
      { stateRevision: { $exists: false } },
      { schemaVersion: { $ne: 2 } },
      {
        $and: [
          { profile: { $exists: true } },
          { $or: [{ dataProfilesBySlot: { $exists: false } }, { dataProfilesBySlot: {} }] },
        ],
      },
    ],
  });
  const stats = { mode: apply ? 'apply' : 'dry-run', scanned: 0, changed: 0, failed: 0, failures: [] };
  for await (const session of cursor) {
    stats.scanned += 1;
    try {
      const set = { schemaVersion: 2 };
      if (!Number.isInteger(session.stateRevision)) set.stateRevision = 0;
      const currentProfiles = session.dataProfilesBySlot;
      const profilesAreEmpty = !currentProfiles || Object.keys(currentProfiles).length === 0;
      if (profilesAreEmpty && session.profile) set.dataProfilesBySlot = profilesBySlot(session.profile);
      if (apply) await sessions.updateOne({ _id: session._id }, { $set: set });
      stats.changed += 1;
    } catch (error) {
      stats.failed += 1;
      stats.failures.push({ sessionId: String(session._id), error: error.message });
    }
  }

  if (apply) {
    await connection.collection('agentRuns').createIndex({ session_id: 1, created_at: -1 });
    await connection.collection('agentRunSlots').createIndex({ run_id: 1, slot_id: 1, attempt: 1 }, { unique: true });
    await connection.collection('agentFileReferences').createIndex({ fileId: 1 }, { unique: true });
    await connection.collection('agentFileBindings').createIndex({ sessionId: 1, slotId: 1 }, { unique: true });
  }
  console.log(JSON.stringify(stats, null, 2));
  await connection.close();
  if (stats.failed) process.exitCode = 1;
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
